#!/usr/bin/env python3
"""Phase 4 / B5: end-to-end checks of the umT5 ANE encoder (runner --t5 / --generate --token-ids).

  t5_e2e.py free       all prompts free-running on the ANE (runner --t5, one process per prompt): final embedding vs
                       the fp32 HF reference, next to chain (i) (int8 graph, fp32) and chain (ii) (HF bf16); per-layer
                       growth of the error of the RMS-normalised hidden state for p0, p1 and the two worst prompts;
                       warm timing (p0 x3); .cpuOnly / .cpuAndGPU encoder totals and errors (p0, p1)
  t5_e2e.py regress    old path: runner --generate with the precomputed p0 embeddings == phase3/determinism.json
  t5_e2e.py step1      p0, p1: step-1 x0 with ANE-encoded text vs the same run with the reference embeddings
  t5_e2e.py gen        full generation from text (driver run_wan22_coreml.py generate --text) for 4 prompts
  t5_e2e.py twice      full generate from text twice in a row; every stage whose load in run 2 exceeds 5 s
Results -> phase4/e2e/*.json
"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_common as C  # noqa: E402
import t5_layer0 as L0  # noqa: E402
import t5_layers as TL  # noqa: E402
import t5_final as TF  # noqa: E402

E2E = C.P4 / "e2e"
WORK = C.TMP / "e2e"
PY = sys.executable
WATCH = str(Path(__file__).resolve().parent / "wan22_watch.py")
NEW_PROMPTS = {
    "new_en": "A red fox trots through fresh snow in a birch forest, soft morning light, gentle tracking shot, cinematic.",
    "new_zh": "清晨的湖面上,一只白鹭展翅起飞,水面泛起层层涟漪,远处是薄雾笼罩的青山,电影感,慢动作。",
}


def watched(cmd, log, limit=1800):
    from wan_probe import watched as w
    st, wall, pk = w([str(x) for x in cmd], log, limit)
    return st, wall, pk


def write_ids(d, ids):
    d.mkdir(parents=True, exist_ok=True)
    np.asarray(ids, "<i4").tofile(d / "ids.i32")
    return d / "ids.i32"


def emb_metrics(hat, ref):
    hat, ref = np.asarray(hat, np.float64), np.asarray(ref, np.float64)
    cs = (hat * ref).sum(1) / (np.linalg.norm(hat, axis=1) * np.linalg.norm(ref, axis=1))
    return dict(rel=C.rel(hat, ref), cos_min=float(cs.min()), cos_mean=float(cs.mean()), finite=bool(np.isfinite(hat).all()),
                max_abs=float(np.abs(hat).max()))


def rmsn(x):
    x = np.asarray(x, np.float64)
    return x / np.sqrt((x * x).mean(-1, keepdims=True))


def tok_cos(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def worst_tokens(p, emb, E, c1, c2, k=3):
    """The k tokens with the lowest ANE cosine: piece, cosines of ANE / chain (i) / chain (ii), reference row norm
    (relative to the prompt's median row norm) and the layer-23 hidden state's max |h| / rms for that token."""
    ca, c1s, c2s = tok_cos(emb, E), tok_cos(c1, E), tok_cos(c2, E)
    nE = np.linalg.norm(np.asarray(E, np.float64), axis=1)
    h23 = np.asarray(TL.ref_out(23, p["name"]), np.float64)
    crest = np.abs(h23).max(1) / np.sqrt((h23 * h23).mean(1))
    out = []
    for t in np.argsort(ca)[:k]:
        out.append(dict(token=int(t), piece=p["pieces"][t], cos_ane=float(ca[t]), cos_chain_i=float(c1s[t]), cos_chain_ii=float(c2s[t]),
                        ref_norm_over_median=float(nE[t] / np.median(nE)), h23_max_abs=float(np.abs(h23[t]).max()),
                        h23_crest=float(crest[t]), rel_err_token=float(np.linalg.norm(np.asarray(emb[t], np.float64) - E[t]) / nE[t])))
    return out


def group_table(per, P, key):
    out = {}
    for g in L0.GROUPS:
        v = [per[p["name"]][key] for p in P if p["group"] == g]
        out[g] = dict(rel_max=max(x["rel"] for x in v), rel_median=float(np.median([x["rel"] for x in v])),
                      rel_mean=float(np.mean([x["rel"] for x in v])), cos_min=min(x["cos_min"] for x in v),
                      cos_mean=float(np.mean([x["cos_mean"] for x in v])))
    return out


def run_t5(name, ids, units="ane", dump=False, tag="", limit=1800):
    d = WORK / f"{name}{tag}"
    idf = write_ids(d, ids)
    cmd = [C.RUNNER, "--t5", C.STAGE, "--token-ids", idf, "--out", d, "--units", units]
    if dump:
        cmd += ["--dump-dir", d / "dump"]
    st, wall, pk = watched(cmd, C.LOGS / f"e2e_t5_{units}.log", limit)
    if st != "ok":
        raise RuntimeError(f"runner {st} for {name} {units}")
    tim = json.loads((d / "t5_timing.json").read_text())
    emb = C.rbin(d / "text_emb.bin", (C.S, C.D))
    return d, emb, tim, wall


def cmd_free(a):
    E2E.mkdir(parents=True, exist_ok=True)
    P = L0.prompts()
    gain = np.load(TF.FD / "gain.npy")
    per, tims = {}, {}
    if getattr(a, "rest", False):                 # reuse the saved per-prompt pass, run only the remaining parts
        res = json.loads((E2E / "free.json").read_text())
        return free_rest(a, P, res)
    for i, p in enumerate(P):
        Lp = len(p["ids"])
        d, emb, tim, wall = run_t5(p["name"], p["ids"], dump=p["name"] in ("p0", "p1"))
        E = np.load(TF.FD / "E_ref" / f"{p['name']}.npy")
        c1 = TF.final_norm_ref(gain, np.load(TL.CH1 / "23" / f"{p['name']}.npy"))
        c2 = TF.final_norm_ref(gain, np.load(TL.CH2 / "23" / f"{p['name']}.npy"))
        per[p["name"]] = dict(L=Lp, ane=emb_metrics(emb[:Lp], E), chain_i=emb_metrics(c1, E), chain_ii=emb_metrics(c2, E),
                              ane_pad_rows_zero=bool(np.all(emb[Lp:] == 0)), worst_tokens=worst_tokens(p, emb[:Lp], E, c1, c2))
        tims[p["name"]] = dict(encoder_total_ms=tim["encoder_total_ms"], load_sum_ms=tim["layers_load_sum_ms"],
                               predict_sum_ms=tim["layers_predict_sum_ms"], wall_s=round(wall, 2),
                               process_s=tim.get("total_wall_s_from_process_start"), peak_rss_mb=tim["peak_rss_mb"],
                               first=(i == 0), per_layer=tim["per_layer"] if i == 0 else None)
        C.plog(f"B5 free {p['name']} L={Lp}: ANE rel {per[p['name']]['ane']['rel']:.4f} cos_min {per[p['name']]['ane']['cos_min']:.5f} | "
               f"chain(i) {per[p['name']]['chain_i']['rel']:.4f} | chain(ii) {per[p['name']]['chain_ii']['rel']:.4f} | "
               f"encoder {tim['encoder_total_ms']:.0f} ms")
        if p["name"] not in ("p0", "p1"):
            for f in d.iterdir():
                if f.is_file():
                    f.unlink()
    res = dict(per_prompt=per, groups={k: group_table(per, P, k) for k in ("ane", "chain_i", "chain_ii")},
               first_pass_timing=tims)
    (E2E / "free.json").write_text(json.dumps(res, indent=1, default=float))
    return free_rest(a, P, res)


def free_rest(a, P, res):
    per = res["per_prompt"]
    worst = sorted((pp for pp in per if pp not in ("p0", "p1")), key=lambda k: -per[k]["ane"]["rel"])[:2]
    res["worst_two"] = worst
    names = ["p0", "p1"] + worst
    for nm in worst:
        p = next(q for q in P if q["name"] == nm)
        run_t5(nm, p["ids"], dump=True)
    growth = {}
    for nm in names:
        Lp = len(next(q for q in P if q["name"] == nm)["ids"])
        rows = []
        for L in range(24):
            ref = TL.ref_out(L, nm)
            h = C.rbin(WORK / nm / "dump" / f"hidden_after_{L:02d}.bin", (C.S, C.D))[:Lp] * TL.RVAL
            f1, f2 = TL.CH1 / f"{L:02d}" / f"{nm}.npy", TL.CH2 / f"{L:02d}" / f"{nm}.npy"   # chain states kept for p0/p1 only
            c1 = np.load(f1) if f1.exists() else None
            c2 = np.load(f2) if f2.exists() else None
            rows.append(dict(layer=L, ane=C.rel(rmsn(h), rmsn(ref)), chain_i=None if c1 is None else C.rel(rmsn(c1), rmsn(ref)),
                             chain_ii=None if c2 is None else C.rel(rmsn(c2), rmsn(ref)),
                             max_abs_ref=float(np.abs(ref).max()), max_abs_ane=float(np.abs(h).max())))
        growth[nm] = rows
    res["per_layer_growth_rmsnorm_rel"] = growth
    # warm timing (p0 three more times)
    p0 = next(q for q in P if q["name"] == "p0")
    warm = []
    for k in range(3):
        _, emb, tim, wall = run_t5("p0", p0["ids"], tag="_warm")
        warm.append(dict(encoder_total_ms=tim["encoder_total_ms"], load_sum_ms=tim["layers_load_sum_ms"],
                         predict_sum_ms=tim["layers_predict_sum_ms"], final_total_ms=tim["final_total_ms"],
                         lookup_ms=tim["embedding_lookup_ms"], process_s=tim.get("total_wall_s_from_process_start"),
                         peak_rss_mb=tim["peak_rss_mb"], per_layer=tim["per_layer"] if k == 2 else None))
    res["warm_timing_p0"] = warm
    # prefetch variant (warm)
    d = WORK / "p0_prefetch"
    idf = write_ids(d, p0["ids"])
    watched([C.RUNNER, "--t5", C.STAGE, "--token-ids", idf, "--out", d, "--prefetch"], C.LOGS / "e2e_t5_prefetch.log")
    tp = json.loads((d / "t5_timing.json").read_text())
    res["warm_timing_p0_prefetch"] = {k: tp[k] for k in ("encoder_total_ms", "layers_load_sum_ms", "layers_predict_sum_ms", "prefetch_wait_ms", "peak_rss_mb")}
    # other compute units
    units = {}
    for u in a.units.split(","):
        units[u] = {}
        for nm in ("p0", "p1"):
            p = next(q for q in P if q["name"] == nm)
            try:
                _, emb, tim, wall = run_t5(nm, p["ids"], units=u, tag=f"_{u}", limit=a.limit)
            except RuntimeError as ex:
                units[u][nm] = dict(error=str(ex))
                C.plog(f"B5 units {u} {nm}: {ex}")
                continue
            E = np.load(TF.FD / "E_ref" / f"{nm}.npy")
            units[u][nm] = dict(encoder_total_ms=tim["encoder_total_ms"], load_sum_ms=tim["layers_load_sum_ms"],
                                predict_sum_ms=tim["layers_predict_sum_ms"], peak_rss_mb=tim["peak_rss_mb"],
                                **emb_metrics(emb[:len(p["ids"])], E))
            C.plog(f"B5 units {u} {nm}: total {tim['encoder_total_ms']:.0f} ms, rel {units[u][nm]['rel']:.4f}")
    res.setdefault("other_units", {}).update(units)
    (E2E / "free.json").write_text(json.dumps(res, indent=1, default=float))
    C.plog(f"B5 free groups ANE {json.dumps(res['groups']['ane'])} | chain(i) {json.dumps(res['groups']['chain_i'])} | "
           f"chain(ii) {json.dumps(res['groups']['chain_ii'])}; worst {worst}")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_regress(a):
    import run_wan22_coreml as R
    E2E.mkdir(parents=True, exist_ok=True)
    inp, out = WORK / "regress_in", WORK / "regress_out"
    L = R.write_inputs(inp, "p0")
    out.mkdir(parents=True, exist_ok=True)
    st, wall, pk = watched([C.RUNNER, "--generate", C.STAGE, "--inputs", inp, "--out", out, "--text-len", L, "--steps", 3,
                            "--dump-latents"], C.LOGS / "e2e_regress.log")
    ref = json.loads((C.RES / "phase3" / "determinism.json").read_text())["hashes"]["p0"]
    got = {f: sha(out / f) for f in ref}
    res = dict(status=st, wall_s=round(wall, 1), hashes=got, reference="phase3/determinism.json hashes.p0",
               identical={f: got[f] == ref[f] for f in ref}, all_identical=all(got[f] == ref[f] for f in ref),
               timing=json.loads((out / "timing.json").read_text()))
    (E2E / "regress.json").write_text(json.dumps(res, indent=1))
    C.plog(f"B5 regress: all identical {res['all_identical']} {res['identical']}")
    for f in list(out.iterdir()) + list(inp.iterdir()):
        f.unlink()
    out.rmdir()
    inp.rmdir()


def cmd_step1(a):
    import run_wan22_coreml as R
    E2E.mkdir(parents=True, exist_ok=True)
    P = {p["name"]: p for p in L0.prompts()}
    res = {}
    for nm in ("p0", "p1"):
        inp = WORK / f"step1_in_{nm}"
        L = R.write_inputs(inp, nm)
        idf = write_ids(inp, P[nm]["ids"])
        assert L == len(P[nm]["ids"])
        o_ref, o_ane = WORK / f"step1_ref_{nm}", WORK / f"step1_ane_{nm}"
        for o in (o_ref, o_ane):
            o.mkdir(parents=True, exist_ok=True)
        watched([C.RUNNER, "--generate", C.STAGE, "--inputs", inp, "--out", o_ref, "--text-len", L, "--steps", 1, "--no-decode",
                 "--dump-latents"], C.LOGS / "e2e_step1.log")
        watched([C.RUNNER, "--generate", C.STAGE, "--inputs", inp, "--out", o_ane, "--token-ids", idf, "--steps", 1, "--no-decode",
                 "--dump-latents"], C.LOGS / "e2e_step1.log")
        x_ref = C.rbin(o_ref / "x0_step1.bin")
        x_ane = C.rbin(o_ane / "x0_step1.bin")
        x0 = R.to_tchw(np.load(R.P2_STEP[nm](1))).ravel()
        res[nm] = dict(rel_ane_text_vs_ref_text=C.rel(x_ane, x_ref), cos=float(x_ane @ x_ref / (np.linalg.norm(x_ane) * np.linalg.norm(x_ref))),
                       ref_text_run_vs_phase2_torch_step1=C.rel(x_ref, x0), ane_text_run_vs_phase2_torch_step1=C.rel(x_ane, x0),
                       timing_ane=json.loads((o_ane / "timing.json").read_text()).get("text_encoder", {}).get("encoder_total_ms"))
        C.plog(f"B5 step1 {nm}: {json.dumps(res[nm])}")
        for d in (inp, o_ref, o_ane):
            for f in d.iterdir():
                f.unlink()
            d.rmdir()
    (E2E / "step1.json").write_text(json.dumps(res, indent=1))


def driver_gen(tag, text, compare=None):
    cmd = [PY, str(Path(__file__).resolve().parent / "run_wan22_coreml.py"), "generate", "--text", text, "--tag", tag, "--dump-latents"]
    if compare:
        cmd += ["--compare-prompt", compare]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    (C.LOGS / f"e2e_gen_{tag}.driver.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"driver failed for {tag}: {r.stderr[-500:]}")
    return json.loads((C.P4 / "gen" / f"{tag}_compare.json").read_text()), time.time() - t0


def cmd_gen(a):
    E2E.mkdir(parents=True, exist_ok=True)
    P = {p["name"]: p for p in L0.prompts()}
    res = {}
    for tag, text, cmp in (("p0_text", P["p0"]["text"], "p0"), ("p1_text", P["p1"]["text"], "p1"),
                           ("new_en", NEW_PROMPTS["new_en"], None), ("new_zh", NEW_PROMPTS["new_zh"], None)):
        r, wall = driver_gen(tag, text, cmp)
        tim = r["timing"]
        res[tag] = dict(text=text, L=r["text_len"], driver_wall_s=round(wall, 1), media=r.get("media"),
                        compare=r.get("compare"), total_wall_s_from_process_start=tim.get("total_wall_s_from_process_start"),
                        encoder_total_ms=tim.get("text_encoder", {}).get("encoder_total_ms"), peak_rss_mb=tim.get("peak_rss_mb"),
                        encoder_max_abs_emb=tim.get("text_encoder", {}).get("max_abs_emb"),
                        encoder_nonfinite=tim.get("text_encoder", {}).get("nonfinite"))
        C.plog(f"B5 gen {tag}: L {r['text_len']}, total {tim.get('total_wall_s_from_process_start')} s, encoder "
               f"{res[tag]['encoder_total_ms']} ms, media {(r.get('media') or {}).get('mp4')}")
    (E2E / "gen.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


def slow_loads(tim, thr=5000):
    out = []
    te = tim.get("text_encoder", {})
    for r in te.get("per_layer", []):
        if r["load_ms"] > thr:
            out.append([f"T5Layer{int(r['layer']):02d}", r["load_ms"]])
    if te.get("final_load_ms", 0) > thr:
        out.append(["T5Final", te["final_load_ms"]])
    if tim.get("text_projection", {}).get("load_ms", 0) > thr:
        out.append(["TextProj", tim["text_projection"]["load_ms"]])
    for k, v in (tim.get("small_models_load_ms") or {}).items():
        if k != "total" and v > thr:
            out.append([k, v])
    for s in tim.get("steps", []):
        for b in s["blocks"]["per_block"]:
            if b["load_ms"] > thr:
                out.append([f"step{s['step']} Block{int(b['block']):02d}", b["load_ms"]])
    if isinstance(tim.get("decoder"), dict) and tim["decoder"].get("load_ms", 0) > thr:
        out.append(["TaeDecoder", tim["decoder"]["load_ms"]])
    return out


def cmd_twice(a):
    E2E.mkdir(parents=True, exist_ok=True)
    P = {p["name"]: p for p in L0.prompts()}
    runs = []
    for k in (1, 2):
        r, wall = driver_gen(f"p0_twice{k}", P["p0"]["text"], "p0")
        tim = r["timing"]
        runs.append(dict(run=k, total_wall_s_from_process_start=tim.get("total_wall_s_from_process_start"),
                         encoder=dict(total_ms=tim["text_encoder"]["encoder_total_ms"], load_sum_ms=tim["text_encoder"]["layers_load_sum_ms"],
                                      predict_sum_ms=tim["text_encoder"]["layers_predict_sum_ms"]),
                         steps=[dict(step=s["step"], blocks_wall_ms=s["blocks"]["wall_ms"], load_sum_ms=s["blocks"]["load_sum_ms"],
                                     predict_sum_ms=s["blocks"]["predict_sum_ms"]) for s in tim["steps"]],
                         decoder_total_ms=(tim.get("decoder") or {}).get("total_ms") if isinstance(tim.get("decoder"), dict) else None,
                         peak_rss_mb=tim.get("peak_rss_mb"), slow_loads_over_5s=slow_loads(tim),
                         x0_final_vs_phase2=(r.get("compare") or {}).get("x0_final_vs_phase2")))
        C.plog(f"B5 twice run {k}: total {runs[-1]['total_wall_s_from_process_start']} s, slow loads {runs[-1]['slow_loads_over_5s']}")
    (E2E / "twice.json").write_text(json.dumps(dict(runs=runs), indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("free", "regress", "step1", "gen", "twice"):
        c = sp.add_parser(n)
        if n == "free":
            c.add_argument("--rest", action="store_true")
            c.add_argument("--units", default="cpu,gpu")
            c.add_argument("--limit", type=float, default=1800)
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    {"free": cmd_free, "regress": cmd_regress, "step1": cmd_step1, "gen": cmd_gen, "twice": cmd_twice}[a.cmd](a)


if __name__ == "__main__":
    main()
