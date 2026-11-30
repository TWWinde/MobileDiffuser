#!/usr/bin/env python3
"""Phase 4 / A5: umT5 token-embedding table (shared.weight [256384,4096] bf16, 2.10 GB) -> int8 lookup file.

ONE remote read of the table (64 MB HTTP ranges via wan22_http.get_range, offsets from the local index), held in RAM
as a preallocated uint16 array; raw values are never written to disk. While it is in RAM:
  1. save exact fp32 rows of every prompt token + 2000 random rows  -> phase4/embed/rows_exact.npz
  2. per-row / per-column statistics                                 -> phase4/embed/stats.npz
  3. evaluate quantisation schemes over the whole vocabulary         -> phase4/embed/schemes.json
  4. write the chosen scheme                                         -> STAGE/t5_embed.* + t5_embed.json
  5. keep the table alive and poll phase4/ctl/embed.json for up to an hour ({"seq": k, "exec": FILE} runs FILE with
     the table in scope; {"exit": true} ends) so a fix never needs a second fetch.

  t5_embed.py fake [--rows N]    whole pipeline on a synthetic table (no network), outputs under phase4/tmp/embed_fake
  t5_embed.py fetch              the real thing (run in the background, not under a memory-killing watchdog)
"""
import argparse, json, os, sys, time, traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_common as C  # noqa: E402

V, DIM = 256384, 4096
SHARD = C.TE[0]
BASE = 9656                       # index_report.json header_bytes of shard 1
OFF = (2835505152, 4935802880)    # shared.weight data offsets (index tsv)
PIECE = 64 << 20
CHUNK = 4096


def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


# ------------------------------------------------------------------ quantisers (rows x [n,4096] float64 -> deq)
def q_rowabs(x, col=None):
    y = x / col if col is not None else x
    s = np.abs(y).max(1, keepdims=True) / 127.0
    s[s == 0] = 1.0
    q = np.clip(np.rint(y / s), -127, 127)
    d = q * s
    return (d * col if col is not None else d), q.astype(np.int8), s[:, 0]


def q_outcols(x, cols):
    y = x.copy()
    side = y[:, cols].astype(np.float16)
    y[:, cols] = 0
    d, q, s = q_rowabs(y)
    d[:, cols] = side.astype(np.float64)
    return d, q, s, side


def q_block(x, B):
    n = x.shape[0]
    y = x.reshape(n, DIM // B, B)
    s = (np.abs(y).max(2, keepdims=True) / 127.0).astype(np.float16).astype(np.float64)
    s[s == 0] = 1.0
    q = np.clip(np.rint(y / s), -127, 127)
    return (q * s).reshape(n, DIM)


def gauss_floor():
    g = np.random.default_rng(0).standard_normal((2000, DIM))
    d, _, _ = q_rowabs(g)
    e = np.linalg.norm(d - g, axis=1) / np.linalg.norm(g, axis=1)
    return dict(median=float(np.median(e)), p99=float(np.percentile(e, 99)), max=float(e.max()))


def summarise(err, valid, tab_pieces=None):
    e = err[valid]
    order = np.argsort(-np.where(valid, err, -1))[:10]
    return dict(median=float(np.median(e)), p99=float(np.percentile(e, 99)), p999=float(np.percentile(e, 99.9)),
                max=float(e.max()), worst_rows=[int(i) for i in order],
                worst_err=[float(err[i]) for i in order],
                worst_pieces=[tab_pieces(int(i)) for i in order] if tab_pieces else None)


# ------------------------------------------------------------------ pipeline
class Ctx:
    def __init__(self, tab, out, stage_out, fake):
        self.tab, self.out, self.stage_out, self.fake = tab, Path(out), Path(stage_out), fake
        self.out.mkdir(parents=True, exist_ok=True)
        self.n = tab.shape[0]

    def rows(self, a, b):
        return bf16_to_f32(self.tab[a:b]).astype(np.float64)


def step_exact_rows(cx, prompt_ids):
    ids = sorted({i for i in prompt_ids if i < cx.n})
    rng = np.random.default_rng(20261128)
    pool = np.setdiff1d(np.arange(cx.n), ids)
    rnd = np.sort(rng.choice(pool, size=min(2000, len(pool)), replace=False))
    allids = np.array(sorted(set(ids) | set(rnd.tolist())), np.int64)
    np.savez(cx.out / "rows_exact.npz", ids=allids, rows=bf16_to_f32(cx.tab[allids]),
             prompt_ids=np.array(ids, np.int64), random_ids=rnd)
    C.plog(f"A5 exact rows saved: {len(ids)} prompt tokens + {len(rnd)} random -> {cx.out / 'rows_exact.npz'}")


def step_stats(cx):
    rmax, rrms = np.zeros(cx.n), np.zeros(cx.n)
    cmax, css, cnt = np.zeros(DIM), np.zeros(DIM), 0
    argmax_col = np.zeros(cx.n, np.int32)
    for a in range(0, cx.n, CHUNK):
        x = cx.rows(a, min(cx.n, a + CHUNK))
        ax = np.abs(x)
        rmax[a:a + len(x)] = ax.max(1)
        argmax_col[a:a + len(x)] = ax.argmax(1)
        rrms[a:a + len(x)] = np.sqrt((x * x).mean(1))
        cmax = np.maximum(cmax, ax.max(0))
        css += (x * x).sum(0)
        cnt += len(x)
    crms = np.sqrt(css / cnt)
    np.savez(cx.out / "stats.npz", row_max=rmax, row_rms=rrms, row_argmax_col=argmax_col, col_max=cmax, col_rms=crms)
    st = dict(zero_rows=int((rmax == 0).sum()), row_max_max=float(rmax.max()), row_max_median=float(np.median(rmax)),
              row_rms_median=float(np.median(rrms)), row_crest_median=float(np.median(rmax / np.maximum(rrms, 1e-30))),
              row_crest_p999=float(np.percentile(rmax / np.maximum(rrms, 1e-30), 99.9)),
              col_max_top16=[[int(j), float(cmax[j])] for j in np.argsort(-cmax)[:16]],
              col_rms_top16=[[int(j), float(crms[j])] for j in np.argsort(-crms)[:16]],
              col_rms_median=float(np.median(crms)),
              argmax_col_top8=[[int(j), int(c)] for j, c in zip(*np.unique(argmax_col, return_counts=True))
                               if c >= np.sort(np.bincount(argmax_col, minlength=DIM))[-8]][:8])
    C.plog(f"A5 stats: {json.dumps(st)}")
    return st, rmax, cmax, crms


def step_schemes(cx, rmax, cmax, crms, pieces):
    valid = rmax > 0
    top = np.argsort(-cmax)
    colf_rms = np.clip(crms / np.median(crms), 1 / 64, 64)
    schemes = {
        "A_row": dict(bytes=cx.n * (DIM + 4), fn=lambda x: q_rowabs(x)[0]),
        "B_row_x_colrms": dict(bytes=cx.n * (DIM + 4) + DIM * 4, fn=lambda x: q_rowabs(x, colf_rms)[0]),
        "C_row_side8": dict(bytes=cx.n * (DIM + 4 + 8 * 2), fn=lambda x: q_outcols(x, top[:8])[0]),
        "C_row_side32": dict(bytes=cx.n * (DIM + 4 + 32 * 2), fn=lambda x: q_outcols(x, top[:32])[0]),
        "D_block512": dict(bytes=cx.n * (DIM + 8 * 2), fn=lambda x: q_block(x, 512)),
        "D_block128": dict(bytes=cx.n * (DIM + 32 * 2), fn=lambda x: q_block(x, 128)),
    }
    errs = {k: np.zeros(cx.n) for k in schemes}
    t0 = time.time()
    for a in range(0, cx.n, CHUNK):
        x = cx.rows(a, min(cx.n, a + CHUNK))
        nx = np.linalg.norm(x, axis=1)
        nx[nx == 0] = 1
        for k, s in schemes.items():
            errs[k][a:a + len(x)] = np.linalg.norm(s["fn"](x) - x, axis=1) / nx
    gf = gauss_floor()
    rep = dict(gauss_floor_rowabs_int8=gf, n_rows=cx.n, n_valid=int(valid.sum()), eval_s=round(time.time() - t0, 1),
               side_columns_top32=[int(j) for j in top[:32]], schemes={})
    for k, s in schemes.items():
        sm = summarise(errs[k], valid, pieces)
        sm.update(bytes=int(s["bytes"]), frac_rows_over_1p5x_floor=float((errs[k][valid] > 1.5 * gf["median"]).mean()),
                  frac_rows_over_2x_floor=float((errs[k][valid] > 2 * gf["median"]).mean()))
        rep["schemes"][k] = sm
    np.savez(cx.out / "scheme_row_errors.npz", **{k: v.astype(np.float32) for k, v in errs.items()})
    (cx.out / "schemes.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    for k, v in rep["schemes"].items():
        C.plog(f"A5 scheme {k}: median {v['median']:.4%} p99 {v['p99']:.4%} p99.9 {v['p999']:.4%} max {v['max']:.4%} "
               f">1.5x floor {v['frac_rows_over_1p5x_floor']:.2e} bytes {v['bytes'] / 1e9:.3f} GB")
    C.plog(f"A5 gauss floor {gf}")
    return rep


def choose(rep):
    """Cheapest scheme with at most 1e-4 of the rows above 1.5x the Gaussian 8-bit floor (my operational reading of
    'close to the floor for essentially all rows')."""
    ok = [(v["bytes"], k) for k, v in rep["schemes"].items() if v["frac_rows_over_1p5x_floor"] <= 1e-4]
    return min(ok)[1] if ok else min((v["p999"], k) for k, v in rep["schemes"].items())[1]


def step_write(cx, scheme, rep):
    """Writes the lookup file. Formats: A_row: int8 [V,D] + float32 row scale [V]; C_row_sideK: + fp16 [V,K] side
    columns (values at the listed columns replace the int8 ones); other schemes raise (not implemented)."""
    so = cx.stage_out
    so.mkdir(parents=True, exist_ok=True)
    side_cols = None
    if scheme.startswith("C_row_side"):
        side_cols = np.array(rep["side_columns_top32"][:int(scheme[len("C_row_side"):])])
    elif scheme != "A_row":
        raise NotImplementedError(scheme)
    fq, fs = open(so / "t5_embed.int8", "wb"), open(so / "t5_embed_rowscale.f32", "wb")
    fc = open(so / "t5_embed_sidecols.f16", "wb") if side_cols is not None else None
    for a in range(0, cx.n, CHUNK):
        x = cx.rows(a, min(cx.n, a + CHUNK))
        if side_cols is None:
            _, q, s = q_rowabs(x)
        else:
            _, q, s, side = q_outcols(x, side_cols)
            fc.write(np.ascontiguousarray(side).tobytes())
        fq.write(np.ascontiguousarray(q).tobytes())
        fs.write(s.astype(np.float32).tobytes())
    for f in (fq, fs, fc):
        if f:
            f.close()
    meta = dict(source="shared.weight of " + SHARD + " (FastWan2.2-TI2V-5B-FullAttn-Diffusers text_encoder), bf16",
                vocab=cx.n, dim=DIM, scheme=scheme,
                files={"t5_embed.int8": f"int8, row-major [{cx.n},{DIM}]",
                       "t5_embed_rowscale.f32": f"float32 little-endian [{cx.n}] per-row scale s_i"}
                | ({"t5_embed_sidecols.f16": f"float16 little-endian [{cx.n},{len(side_cols)}] exact-ish values of the "
                                              f"side columns (in side_columns order)"} if side_cols is not None else {}),
                side_columns=[int(j) for j in side_cols] if side_cols is not None else [],
                decode="e[i, j] = float(q[i, j]) * s[i]; then for k, j in enumerate(side_columns): e[i, j] = side[i, k]",
                quantiser="s_i = max_j |x_ij| / 127 (max taken after zeroing the side columns), q = clip(rint(x / s_i), -127, 127)",
                lookup="text_emb row r (r < L) = e[token_id[r]]; rows >= L are zero (the encoder input; NOT the final embedding)",
                row_error=rep["schemes"][scheme], gauss_floor=rep["gauss_floor_rowabs_int8"])
    (so / "t5_embed.json").write_text(json.dumps(meta, indent=1))
    C.plog(f"A5 wrote {scheme} lookup file to {so} ({C.du_mb(so / 't5_embed.int8')} MB int8)")


def verify_file(cx):
    """Read back the written file for the saved exact rows; compare with the in-RAM table."""
    so = cx.stage_out
    meta = json.loads((so / "t5_embed.json").read_text())
    z = np.load(cx.out / "rows_exact.npz")
    ids = z["ids"]
    q = np.memmap(so / "t5_embed.int8", np.int8, "r", shape=(cx.n, DIM))
    s = np.fromfile(so / "t5_embed_rowscale.f32", np.float32)
    e = q[ids].astype(np.float64) * s[ids, None]
    if meta["side_columns"]:
        side = np.memmap(so / "t5_embed_sidecols.f16", np.float16, "r", shape=(cx.n, len(meta["side_columns"])))
        e[:, meta["side_columns"]] = side[ids].astype(np.float64)
    x = z["rows"].astype(np.float64)
    tabx = bf16_to_f32(cx.tab[ids]).astype(np.float64)
    nx = np.linalg.norm(x, axis=1)
    nx[nx == 0] = 1
    err = np.linalg.norm(e - x, axis=1) / nx
    r = dict(rows_exact_match_table=bool(np.array_equal(x, tabx)), n=len(ids), rel_median=float(np.median(err)),
             rel_max=float(err.max()))
    (cx.out / "verify_file.json").write_text(json.dumps(r, indent=1))
    C.plog(f"A5 file read-back on saved rows: {r}")


def control_loop(cx, ctl, seconds=3600):
    ctl.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    t0 = time.time()
    C.plog(f"A5 control loop: table stays in RAM; write {ctl} as {{\"seq\": k, \"exec\": FILE}} or {{\"exit\": true}}")
    while time.time() - t0 < seconds:
        (ctl.parent / "embed_heartbeat").write_text(time.strftime("%F %T"))
        if ctl.exists():
            try:
                c = json.loads(ctl.read_text())
            except Exception:
                c = {}
            if c.get("exit"):
                C.plog("A5 control loop: exit requested")
                return
            if "seq" in c and c["seq"] not in done:
                done.add(c["seq"])
                log = ctl.parent / f"embed_{c['seq']}.log"
                try:
                    G = dict(cx=cx, np=np, C=C, json=json, M=sys.modules[__name__])
                    exec(compile(Path(c["exec"]).read_text(), c["exec"], "exec"), G)
                    log.write_text("ok\n" + str(G.get("RESULT", "")))
                except Exception:
                    log.write_text(traceback.format_exc())
        time.sleep(5)
    C.plog("A5 control loop: timeout, exiting")


def run(cx, prompt_ids, pieces, ctl):
    step_exact_rows(cx, prompt_ids)
    rep = None
    for name, fn in [("stats", None), ("schemes", None), ("write", None), ("verify", None)]:
        try:
            if name == "stats":
                st, rmax, cmax, crms = step_stats(cx)
            elif name == "schemes":
                rep = step_schemes(cx, rmax, cmax, crms, pieces)
                rep["stats"] = st
                rep["chosen"] = choose(rep)
                (cx.out / "schemes.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
                C.plog(f"A5 chosen scheme: {rep['chosen']}")
            elif name == "write":
                step_write(cx, rep["chosen"], rep)
            else:
                verify_file(cx)
        except Exception:
            C.plog(f"A5 step {name} FAILED (table kept in RAM):\n{traceback.format_exc()}")
            break
    control_loop(cx, ctl)


def prompt_ids_and_pieces():
    pj = json.loads((C.P4 / "prompts.json").read_text())
    ids = sorted({i for p in pj["prompts"] for i in p["ids"]})
    from transformers import T5TokenizerFast
    tok = T5TokenizerFast.from_pretrained(str(C.STAGE / "tokenizer"))
    return ids, (lambda i: tok.convert_ids_to_tokens([i])[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fake", "fetch"])
    ap.add_argument("--rows", type=int, default=20000)
    ap.add_argument("--ctl-seconds", type=int, default=3600)
    a = ap.parse_args()
    ids, pieces = prompt_ids_and_pieces()
    if a.mode == "fake":
        g = np.random.default_rng(1)
        x = g.standard_normal((a.rows, DIM)).astype(np.float32) * 3
        x[:, 17] *= 40
        x[::97, 1234] = 900
        x[5] = 0
        tab = (x.view(np.uint32) >> 16).astype(np.uint16)
        out, so = C.TMP / "embed_fake", C.TMP / "embed_fake" / "stage"
        cx = Ctx(tab, out, so, True)
        step_exact_rows(cx, [i % a.rows for i in ids])
        st, rmax, cmax, crms = step_stats(cx)
        rep = step_schemes(cx, rmax, cmax, crms, pieces)
        rep["chosen"] = choose(rep)
        for sc in ("A_row", "C_row_side8"):
            step_write(cx, sc, rep)
            verify_file(cx)
        control_loop(cx, C.P4 / "ctl" / "embed_fake.json", seconds=6)
        return
    import wan22_http as H
    tab = np.empty((V, DIM), np.uint16)
    flat = tab.reshape(-1).view(np.uint8)
    url = H.url_of(SHARD)
    n = OFF[1] - OFF[0]
    assert n == V * DIM * 2
    t0 = time.time()
    C.plog(f"A5 fetch start: shared.weight {n} bytes from {SHARD} in {PIECE >> 20} MB pieces")
    for s in range(0, n, PIECE):
        e = min(n, s + PIECE)
        data = H.get_range(url, BASE + OFF[0] + s, BASE + OFF[0] + e - 1, "range")
        flat[s:e] = np.frombuffer(data, np.uint8)
        del data
        if (s // PIECE) % 4 == 0:
            C.plog(f"A5 fetch {e / 1e9:.2f}/{n / 1e9:.2f} GB, {e / 1e6 / (time.time() - t0):.1f} MB/s")
    C.plog(f"A5 fetch done: {n} bytes in {time.time() - t0:.1f}s")
    cx = Ctx(tab, C.P4 / "embed", C.STAGE, False)
    run(cx, ids, pieces, C.P4 / "ctl" / "embed.json")


if __name__ == "__main__":
    main()
