#!/usr/bin/env python3
"""Phase 4 / Part B: umT5 encoder layers 0..23 -> T5LayerNN.mlmodelc (one visit per layer), plus free-running chains.

Per layer L (run): fetch block L once (RAM only) -> HF fp32 reference for all prompts (input = HF reference of L-1)
-> SAVE refs + q8 immediately (crash after this point is recoverable without the network) -> bf16 chain step ->
statistics (fp32 graph, raw weights) -> knobs -> G1 (scaled graph, raw weights) -> int8 simulation (q8) -> raw weights
released -> chain (i) step -> build (child) -> teacher-forced ANE run of all prompts (child) -> G2/G3/G4 -> install.

Knobs (layers/NN/knobs.json): R_in = R = 1024; input scales a1 (q,k,v), a2 (wi0,wi1), ao (o), e (wo) from the
integer-domain accumulator rule  max_prompts sum_j |q_ij x_j| * 2^-a <= 2^21 / margin (margin 16); then per OUTPUT
row i of every linear whose calibrated raw output max exceeds T = 512: weights x s_i = 2^-n_i, post-multiply becomes
the constant vector post / s_i; the fp16 row scale (row scale x s_i) must stay >= 2^-12, else the group's input
scale is raised. score_shift (reduced-scale scores) only if max |score| > 65504 / 8.

  t5_layers.py rebuild0                     layer 0 with the knobs (no network) + chains' layer-0 states
  t5_layers.py build --layer L [--out DIR]  (child) stage from q8 + knobs -> int8 -> compile; int8 / scale / op checks
  t5_layers.py ane --layer L --model MC     (child) teacher-forced ANE run of all prompts; G2 / G3 / G4
  t5_layers.py run --from 1 --to 23         (background, no memory-killing watchdog) the per-layer loop
"""
import argparse, json, math, re, shutil, struct, subprocess, sys, time, traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_common as C  # noqa: E402
import t5_stage as T  # noqa: E402
import t5_layer0 as L0  # noqa: E402

LAY = C.P4 / "layers"
REFD = C.P4 / "ref"
CH1, CH2 = C.P4 / "chain_i", C.P4 / "chain_ii"
Q8 = C.P4 / "q8"
BASES = {1: 9656, 2: 16088, 3: 4792}               # header bytes of the three shards (index_report.json)
LAYER_BYTES = 385896448
RVAL = 1024.0
TROW, MARGIN, SCALE_FLOOR = 512.0, 16.0, 2.0 ** -12
GROUP_OF = dict(q="a1", k="a1", v="a1", wi0="a2", wi1="a2", o="ao", wo="e")
OUTDIM = dict(q=C.D, k=C.D, v=C.D, o=C.D, wi0=C.DFF, wi1=C.DFF, wo=C.D)
PY = sys.executable
WATCH = str(Path(__file__).resolve().parent / "wan22_watch.py")


def ldir(L):
    return LAY / f"{L:02d}"


def ref_in(L, name):
    return np.load(L0.REF / f"{name}_in.npy") if L == 0 else ref_out(L - 1, name)


def ref_out(L, name):
    return np.load(L0.REF / f"{name}_out.npy") if L == 0 else np.load(REFD / f"{L:02d}" / f"{name}.npy")


def q8_path(L):
    return Q8 / f"layer{L:02d}.npz"


def status(L):
    p = ldir(L) / "status.json"
    return json.loads(p.read_text()) if p.exists() else {}


def set_status(L, **kw):
    ldir(L).mkdir(parents=True, exist_ok=True)
    s = status(L)
    s.update(kw)
    s.setdefault("log", []).append([time.strftime("%F %T"), sorted(kw)])
    (ldir(L) / "status.json").write_text(json.dumps(s, indent=1, default=str))


# ============================================================================ knobs
def knobs_to_spec(kn):
    rs = {}
    for k, rows in kn.get("rowscale_log2", {}).items():
        v = np.ones(OUTDIM[k], np.float32)
        for r, n in rows.items():
            v[int(r)] = 2.0 ** n
        rs[k] = v
    return dict(R_in=kn["R_in"], R=kn["R"], a1=kn["a1"], a2=kn["a2"], ao=kn["ao"], e=kn["e"], rowscale=rs,
                score_shift=kn.get("score_shift", 0), prefolded=True, output=kn.get("output", "hidden"))


def out_name(spec):
    return "update" if spec.get("output") == "update" else "hidden_out"


def to_hidden(h_in, o, spec):
    """stage output (true scale, real rows) -> new residual (true scale), fp32 residual add for 'update' stages."""
    return np.asarray(h_in, np.float64) + o if spec.get("output") == "update" else o


def choose_knobs(L, bound, chmax, rowscale_fp32, max_score):
    """bound[k]: max over prompts of the per-row integer-domain bound at a = 0 ([out]); chmax[k]: per-row max |raw
    linear output| at baseline (a = 0, s = 1) ([out]); rowscale_fp32[k]: q8 per-row scales."""
    a = {}
    for g in ("a1", "a2", "ao", "e"):
        B = max(float(bound[k].max()) for k in GROUP_OF if GROUP_OF[k] == g)
        a[g] = max(0, int(math.ceil(math.log2(B * MARGIN / 2.0 ** 21))))
    notes, raised = [], {}
    while True:
        rows, bad = {}, set()
        for k in GROUP_OF:
            raw = chmax[k] * 2.0 ** -a[GROUP_OF[k]]
            need = np.where(raw > TROW)[0]
            r = {}
            for i in need:
                n = int(math.ceil(math.log2(raw[i] / TROW)))
                sc16 = float(np.float16(rowscale_fp32[k][i] * 2.0 ** -n))
                if sc16 < SCALE_FLOOR:
                    bad.add(GROUP_OF[k])
                r[str(int(i))] = -n
            if r:
                rows[k] = r
        if not bad:
            break
        for g in bad:
            a[g] += 1
            raised[g] = raised.get(g, 0) + 1
            notes.append(f"{g} raised to {a[g]}: fp16 row scale x s_i would fall below 2^-12")
    kn = dict(layer=L, R_in=RVAL, R=RVAL, output="update", **a, T=TROW, margin=MARGIN, scale_floor=SCALE_FLOOR, rowscale_log2=rows,
              rows_rescaled={k: len(v) for k, v in rows.items()}, raised=raised, notes=notes, score_shift=0)
    if max_score > C.FP16_MAX / 8:
        kn["score_shift"] = int(math.ceil(math.log2(max_score / (C.FP16_MAX / 64))))
        notes.append(f"max |score| {max_score:.0f} within 8x of 65504: score_shift {kn['score_shift']}")
    return kn


def range_report(kn, st):
    """In-graph maxima with the chosen knobs (from the baseline statistics) and headrooms."""
    a = {g: 2.0 ** -kn[g] for g in ("a1", "a2", "ao", "e")}
    spec = knobs_to_spec(kn)
    r = dict(q=st["max_q"], k=st["max_k"], v=st["max_v"] * a["ao"], u0=st["max_u0"], u1=st["max_u1"] * a["e"],
             f=st["max_f"] * a["e"], score=st["max_score"])
    rep = {f"max_{k}": float(v) for k, v in r.items()}
    rep["min_fp16_headroom_intermediates"] = float(C.FP16_MAX / max(r.values()))
    raw, acc = {}, {}
    for k in GROUP_OF:
        s = spec["rowscale"].get(k, np.ones(OUTDIM[k], np.float32))
        raw[k] = float((np.asarray(st["chmax"][k]) * a[GROUP_OF[k]] * s).max())
        acc[k] = float(2.0 ** 21 / (float(np.max(st["bound"][k])) * a[GROUP_OF[k]]))
    rep["raw_linear_out_max"] = raw
    rep["raw_linear_out_headroom_vs_65504"] = {k: C.FP16_MAX / v for k, v in raw.items()}
    rep["accumulator_headroom_vs_2p21"] = acc
    return rep


# ============================================================================ statistics (baseline graph)
def layer_stats(cfg, sd, h_in, P, q8):
    """sd: fp32 block state dict (raw or dequantised). Baseline graph (a = 0, s = 1, R = 1024)."""
    import torch
    st_m = T.build_stage(cfg, sd, dict(R_in=RVAL, R=RVAL))
    z = np.load(q8)
    qabs = {k: np.abs(z[f"{k}_q"].astype(np.float32)) for k in GROUP_OF}
    chmax = {k: np.zeros(OUTDIM[k]) for k in GROUP_OF}
    bound = {k: np.zeros(OUTDIM[k]) for k in GROUP_OF}
    lin_in = dict(q="lin_in_qkv", k="lin_in_qkv", v="lin_in_qkv", o="lin_in_o", wi0="lin_in_wi", wi1="lin_in_wi", wo="lin_in_wo")
    mx = dict(max_q=0, max_k=0, max_v=0, max_u0=0, max_u1=0, max_f=0, max_score=0, max_o=0, max_d=0, max_out=0)
    where = {}
    tok_max = []
    for p, h in zip(P, h_in):
        Lp = h.shape[0]
        ins = T.stage_inputs(h, Lp, RVAL)
        t = st_m.taps(*[torch.from_numpy(ins[k]) for k in ("hidden", "key_bias", "row_mask")])
        for k in GROUP_OF:
            r = t["raw_" + k][0, :Lp].numpy()
            chmax[k] = np.maximum(chmax[k], np.abs(r).max(0))
            xin = np.abs(t[lin_in[k]][0, :Lp].numpy())
            bound[k] = np.maximum(bound[k], (xin @ qabs[k].T).max(0))
        for key, tap in (("max_q", "q"), ("max_k", "k"), ("max_v", "v"), ("max_u0", "u0"), ("max_u1", "u1"),
                         ("max_f", "lin_in_wo"), ("max_o", "o"), ("max_d", "d"), ("max_out", "out")):
            v = t[tap][0, :Lp]
            m = float(v.abs().max()) * (RVAL if tap == "out" else 1.0)
            if m > mx[key]:
                mx[key] = m
                j = np.unravel_index(int(v.abs().argmax()), tuple(v.shape))
                where[key] = [p["name"], [int(x) for x in j]]
        s = t["scores"][0, :, :Lp, :Lp]
        m = float(s.abs().max())
        if m > mx["max_score"]:
            mx["max_score"] = m
            j = np.unravel_index(int(s.abs().argmax()), tuple(s.shape))
            where["max_score"] = [p["name"], [int(x) for x in j]]
        tok_max.append(float(s.min()))
    del st_m
    st = dict(mx, where=where, min_score=float(min(tok_max)), chmax=chmax, bound=bound,
              top_rows={k: [[int(i), float(chmax[k][i])] for i in np.argsort(-chmax[k])[:6]] for k in GROUP_OF},
              bound_log2={k: float(np.log2(bound[k].max())) for k in GROUP_OF})
    return st


def save_stats(L, st, source):
    d = ldir(L)
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "stats_arrays.npz", **{f"chmax_{k}": v for k, v in st["chmax"].items()},
             **{f"bound_{k}": v for k, v in st["bound"].items()})
    js = {k: v for k, v in st.items() if k not in ("chmax", "bound")}
    js["source"] = source
    (d / "stats.json").write_text(json.dumps(js, indent=1, default=float))


def load_stats(L):
    d = ldir(L)
    js = json.loads((d / "stats.json").read_text())
    z = np.load(d / "stats_arrays.npz")
    js["chmax"] = {k: z[f"chmax_{k}"] for k in GROUP_OF}
    js["bound"] = {k: z[f"bound_{k}"] for k in GROUP_OF}
    return js


def stats_from_layer00():
    """Layer 0 statistics recorded in Part A (raw weights): per-row maxima of the baseline taps and int bounds.
    The per-row bound arrays were not saved in Part A; only the max over rows was. The knobs only use the max."""
    rep = json.loads((L0.L0 / "hold_report.json").read_text())
    S = rep["stats"]
    tap = dict(q="q", k="k", v="v", o="o", wi0="u0", wi1="u1", wo="d")
    chmax = {k: np.load(L0.L0 / f"chmax_{tap[k]}.npy")[1] for k in GROUP_OF}
    bound = {k: np.full(OUTDIM[k], 2.0 ** S["int_partial_sum_bound"][k]["log2_max"]) for k in GROUP_OF}
    st = dict(max_q=S["q"]["max_all"][0], max_k=S["k"]["max_all"][0], max_v=S["v"]["max_all"][0],
              max_u0=S["u0"]["max_all"][0], max_u1=S["u1"]["max_all"][0], max_f=S["lin_in_wo"]["max_all"][0],
              max_score=S["scores"]["max_all"][0], max_o=S["o"]["max_all"][0], max_d=S["d"]["max_all"][0],
              max_out=S["h_out"]["max_all"][0], where={k: S[k]["max_all"][1] for k in ("q", "k", "v", "u0", "u1", "lin_in_wo", "scores")},
              chmax=chmax, bound=bound, top_rows={k: [[int(i), float(chmax[k][i])] for i in np.argsort(-chmax[k])[:6]] for k in GROUP_OF},
              bound_log2={k: S["int_partial_sum_bound"][k]["log2_max"] for k in GROUP_OF})
    return st


# ============================================================================ simulations
def sim_stage(cfg, sd, spec, h_ins):
    st = T.build_stage(cfg, sd, spec)
    out = L0.run_stage(st, h_ins, spec["R"])
    del st
    return [to_hidden(h, o, spec) for h, o in zip(h_ins, out)]


def metrics(P, h_in, h_out, hat):
    return L0.brief(L0.group_metrics(P, h_in, h_out, hat, RVAL))


# ============================================================================ children
def blob_fp16(mc, offset):
    """Read one fp16 blob of a compiled model's weights/weight.bin (coremltools blob v2: 64-byte metadata with
    sentinel 0xDEADBEEF, dtype, size, data offset)."""
    with open(Path(mc) / "weights" / "weight.bin", "rb") as f:
        f.seek(offset)
        sentinel, dt, size, off = struct.unpack("<IIQQ", f.read(24))
        assert sentinel == 0xDEADBEEF, hex(sentinel)
        f.seek(off)
        return np.frombuffer(f.read(size), np.float16)


def cmd_build(a):
    cfg = T.hf_config()
    L = a.layer
    kn = json.loads((ldir(L) / "knobs.json").read_text())
    spec = knobs_to_spec(kn)
    sd, _ = L0.load_q8(q8_path(L))
    st = T.build_stage(cfg, sd, spec)
    name = f"T5Layer{L:02d}"
    out = Path(a.out) if a.out else C.TMP / f"build_{L:02d}"
    mc, info = C.convert_compile(st, T.IN_SPECS(), [out_name(spec)], name, out, int8=True)
    del st
    quant = info.pop("_quant")
    z = np.load(q8_path(L))
    mil = (Path(mc) / "model.mil").read_text()
    chk = {}
    for k in GROUP_OF:
        s_i = spec["rowscale"].get(k, np.ones(OUTDIM[k], np.float32))
        want_scale = (z[f"{k}_s"].astype(np.float64) * s_i)
        hits = [q for q in quant if q[2].shape == z[f"{k}_q"].shape and np.array_equal(q[2], z[f"{k}_q"])]
        # compiled blob: the constexpr line of w_<k>
        m = re.search(rf"w_{k}_to_fp16_quantized = constexpr_blockwise_shift_scale\(data = .*?offset = uint64\((\d+)\).*?"
                      rf"scale = tensor<fp16, \[(\d+), 1\]>\(BLOBFILE\(path = string\(\"@model_path/weights/weight.bin\"\), "
                      rf"offset = uint64\((\d+)\)", mil)
        blob = blob_fp16(mc, int(m.group(3))).astype(np.float64) if m else None
        lin = re.search(rf"(\S+) = linear\([^)]*weight = w_{k}_to_fp16_quantized", mil)
        lin_out = lin.group(1) if lin else None
        mul = re.search(rf"= mul\(x = {re.escape(lin_out)}, y = (\S+)\)", mil) if lin_out else None
        ydecl = re.search(rf"tensor<fp16, \[([\d, ]+)\]> {re.escape(mul.group(1))} = const", mil) if mul else None
        chk[k] = dict(int8_identical=len(hits) > 0,
                      blob_scale_rel_err_vs_q8_x_s=float(np.abs(blob / want_scale - 1).max()) if blob is not None else None,
                      blob_min_scale=float(blob.min()) if blob is not None else None,
                      rows_rescaled=int((s_i != 1).sum()),
                      post_mul_separate=bool(mul), post_mul_shape=ydecl.group(1) if ydecl else None)
    info["checks"] = chk
    info["all_int8_identical"] = all(v["int8_identical"] for v in chk.values())
    info["all_scales_carry_s"] = all(v["blob_scale_rel_err_vs_q8_x_s"] is not None and v["blob_scale_rel_err_vs_q8_x_s"] < 2e-3
                                     for v in chk.values())
    info["vector_post_mul_for_rescaled"] = all(v["post_mul_separate"] and v["post_mul_shape"] == f"1, 1, {OUTDIM[k]}"
                                               for k, v in chk.items() if v["rows_rescaled"])
    info["knobs"] = {k: v for k, v in kn.items() if k != "rowscale_log2"}
    (out / f"{name}.build.json").write_text(json.dumps(info, indent=1, default=str))
    C.plog(f"B build {name}: int8 identical {info['all_int8_identical']}, scales carry s {info['all_scales_carry_s']}, "
           f"vector post-mul {info['vector_post_mul_for_rescaled']}, rows rescaled "
           f"{ {k: v['rows_rescaled'] for k, v in chk.items() if v['rows_rescaled']} }, {info['total_s']} s, {info['mlmodelc_mb']} MB")


def token_split(h_in, h_out, h_hat):
    """e_upd for the tokens carrying the largest values (top 2 % of tokens by max |h_out|, at least one) and for
    the remaining tokens (a ratio rule finds none: the massive channels are present in every token)."""
    hi, ho, hh = (np.concatenate([np.asarray(x, np.float64) for x in a]) for a in (h_in, h_out, h_hat))
    tm = np.abs(ho).max(1)
    k = max(1, int(round(0.02 * len(tm))))
    big = np.zeros(len(tm), bool)
    big[np.argsort(-tm)[:k]] = True
    mc = np.argsort(-np.abs(ho).max(0))[:16]
    norm = np.setdiff1d(np.arange(ho.shape[1]), mc)
    r = {}
    for nm, m in (("massive_tokens", big), ("other_tokens", ~big)):
        if m.any():
            d = (ho - hi)[m][:, norm]
            r[nm] = dict(n=int(m.sum()), e_upd_normal=float(np.linalg.norm((hh - ho)[m][:, norm]) / np.linalg.norm(d)),
                         e_upd_all=float(np.linalg.norm((hh - ho)[m]) / np.linalg.norm((ho - hi)[m])))
    return r


def cmd_ane(a):
    import torch
    torch.set_grad_enabled(False)
    L = a.layer
    P = L0.prompts()
    cfg = T.hf_config()
    kn = json.loads((ldir(L) / "knobs.json").read_text())
    spec = knobs_to_spec(kn)
    sd, _ = L0.load_q8(q8_path(L))
    h_in = [ref_in(L, p["name"]).astype(np.float32) for p in P]
    h_out = [ref_out(L, p["name"]).astype(np.float64) for p in P]
    work = C.TMP / f"ane_{L:02d}"
    cases = []
    for p, h in zip(P, h_in):
        ins = T.stage_inputs(h, h.shape[0], RVAL)
        for k, v in ins.items():
            C.wbin(work / p["name"] / "in" / f"{k}.bin", v)
        cases.append((work / p["name"] / "in", work / p["name"] / "out"))
    r = C.run_multi(a.model, cases, C.LOGS / f"ane_L{L:02d}{a.tag}.log", repeat=10, plan=True, limit=1800)
    res = dict(layer=L, model=str(a.model), runner=r)
    if r["status"] != "ok" or "error" in r:
        (ldir(L) / f"ane{a.tag}.json").write_text(json.dumps(res, indent=1, default=str))
        C.plog(f"B ane L{L:02d}: runner failed {r.get('status')} {r.get('error')}")
        sys.exit(3)
    hat, pad_zero, finite, maxs = [], {}, {}, {}
    for p, (ind, outd), h in zip(P, cases, h_in):
        o = C.rbin(outd / f"{out_name(spec)}.bin", (C.S, C.D))
        Lp = len(p["ids"])
        hat.append(to_hidden(h, o[:Lp].astype(np.float64) * RVAL, spec))
        pad_zero[p["name"]] = bool(np.all(o[Lp:] == 0))
        finite[p["name"]] = bool(np.isfinite(o).all())
        maxs[p["name"]] = float(np.abs(o).max())
    st = T.build_stage(cfg, sd, spec)
    sim_ = []
    for h in h_in:
        Lp = h.shape[0]
        ins = T.stage_inputs(h, Lp, RVAL)
        ins["hidden"] = C.f16(ins["hidden"])
        o = st(*[torch.from_numpy(ins[k]) for k in ("hidden", "key_bias", "row_mask")])[0, :Lp].numpy() * RVAL
        sim_.append(to_hidden(h, o.astype(np.float64), spec))
    del st
    res["output"] = out_name(spec)
    res["G2_ane_vs_fp32_same_int8"] = metrics(P, h_in, sim_, hat)
    res["G3_ane_vs_hf"] = metrics(P, h_in, h_out, hat)
    res["sim_fp32_int8_fp16in_vs_hf"] = metrics(P, h_in, h_out, sim_)
    res["G4"] = dict(all_finite=all(finite.values()), pad_rows_exactly_zero=all(pad_zero.values()),
                     non_finite_prompts=[k for k, v in finite.items() if not v],
                     pad_nonzero_prompts=[k for k, v in pad_zero.items() if not v],
                     max_abs_out_scaled=max(maxs.values()),
                     placement=dict(devices=r.get("devices"), non_ane=r.get("non_ane")))
    res["timing"] = dict(first_load_s=r.get("first_load_s"), first_case_predict_ms=r["case_predict_ms"][0],
                         median_case_predict_ms=float(np.median([c[0] for c in r["case_predict_ms"][1:]])),
                         peak_rss_mb=r.get("final_peak_rss_mb"))
    split = {}
    for g in L0.GROUPS:
        idx = [i for i, p in enumerate(P) if p["group"] == g]
        split[g] = dict(G2=token_split([h_in[i] for i in idx], [sim_[i] for i in idx], [hat[i] for i in idx]),
                        G3=token_split([h_in[i] for i in idx], [h_out[i] for i in idx], [hat[i] for i in idx]))
    res["token_split"] = split
    per = {}
    for i, p in enumerate(P):
        m3 = C.layer_metrics([h_in[i]], [h_out[i]], [hat[i]])
        m2 = C.layer_metrics([h_in[i]], [sim_[i]], [hat[i]])
        per[p["name"]] = dict(G3_all=m3["e_upd_all"], G3_normal=m3["e_upd_normal"], G2_all=m2["e_upd_all"],
                              G2_normal=m2["e_upd_normal"], cos_min=m3["cos_tok_min"])
    res["per_prompt"] = per
    (ldir(L) / f"ane{a.tag}.json").write_text(json.dumps(res, indent=1, default=str))
    shutil.rmtree(work)
    g2 = res["G2_ane_vs_fp32_same_int8"]
    g3 = res["G3_ane_vs_hf"]
    C.plog(f"B ane L{L:02d}{a.tag}: G2 all/normal " + " ".join(f"{g}:{g2[g]['e_upd_all']:.5f}/{g2[g]['e_upd_normal']:.5f}" for g in g2)
           + " | G3 " + " ".join(f"{g}:{g3[g]['e_upd_all']:.5f}/{g3[g]['e_upd_normal']:.5f}" for g in g3)
           + f" | G4 finite {res['G4']['all_finite']} pad0 {res['G4']['pad_rows_exactly_zero']} max/R {res['G4']['max_abs_out_scaled']:.1f} "
           f"{r.get('devices')} {r.get('non_ane')} | {res['timing']}")


def gates(L, kn_sims, ane):
    g = {}
    if kn_sims.get("G1") is not None:
        g["G1"] = max(kn_sims["G1"][x]["e_upd_all"] for x in L0.GROUPS) <= 1e-4
    g2 = ane["G2_ane_vs_fp32_same_int8"]
    g["G2"] = max(max(g2[x]["e_upd_all"], g2[x]["e_upd_normal"]) for x in L0.GROUPS) <= 0.01
    g3 = ane["G3_ane_vs_hf"]
    g["G3_normal_le_5pct"] = max(g3[x]["e_upd_normal"] for x in L0.GROUPS) <= 0.05
    g4 = ane["G4"]
    g["G4"] = g4["all_finite"] and g4["pad_rows_exactly_zero"] and not g4["placement"]["non_ane"]
    return g


def child(args, log, limit=1800):
    r = subprocess.run([PY, WATCH, "--limit", str(limit), "--log", str(log), "--", PY, __file__] + [str(x) for x in args],
                       capture_output=True, text=True)
    return r.returncode == 0, r.stdout.strip()[-400:]


# ============================================================================ rebuild layer 0 (B1)
def cmd_rebuild0(a):
    import torch
    torch.set_grad_enabled(False)
    cfg = T.hf_config()
    P = L0.prompts()
    L = 0
    ldir(0).mkdir(parents=True, exist_ok=True)
    shutil.copy(L0.Q8 / "layer00.npz", q8_path(0)) if not q8_path(0).exists() else None
    st = stats_from_layer00()
    save_stats(0, st, "Part A hold (raw weights); per-row bound arrays filled with the max over rows")
    z = np.load(q8_path(0))
    kn = choose_knobs(0, st["bound"], st["chmax"], {k: z[f"{k}_s"] for k in GROUP_OF}, st["max_score"])
    kn["range"] = range_report(kn, st)
    (ldir(0) / "knobs.json").write_text(json.dumps(kn, indent=1, default=float))
    C.plog(f"B1 knobs L00: a1 {kn['a1']} a2 {kn['a2']} ao {kn['ao']} e {kn['e']} rows rescaled {kn['rows_rescaled']} {kn['notes']}")
    h_in = [ref_in(0, p["name"]) for p in P]
    h_out = [ref_out(0, p["name"]).astype(np.float64) for p in P]
    sd, _ = L0.load_q8(q8_path(0))
    sims = dict(sim_int8_knobs_vs_hf=metrics(P, h_in, h_out, sim_stage(cfg, sd, knobs_to_spec(kn), h_in)))
    # chains' layer-0 states: (i) int8 graph from the quantised embedding rows; (ii) bf16(HF fp32 layer-0 output)
    qe = L0.embed_rows_q8([i for p in P for i in p["ids"]])
    hq = [np.stack([qe[i] for i in p["ids"]]).astype(np.float32) for p in P]
    c1 = sim_stage(cfg, sd, knobs_to_spec(kn), hq)
    for d in (CH1 / "00", CH2 / "00", CH1 / "in", CH2 / "in"):
        d.mkdir(parents=True, exist_ok=True)
    for p, h, o, hr in zip(P, hq, c1, h_in):
        np.save(CH1 / "in" / f"{p['name']}.npy", h)
        np.save(CH1 / "00" / f"{p['name']}.npy", o.astype(np.float32))
        o2 = torch.from_numpy(ref_out(0, p["name"])).to(torch.bfloat16).float().numpy()
        np.save(CH2 / "00" / f"{p['name']}.npy", o2)
    sims["chain_ii_layer0_note"] = "chain (ii) layer-0 state = bf16(HF fp32 layer-0 output): layer 0's own bf16 compute noise is not included"
    (ldir(0) / "sims.json").write_text(json.dumps(sims, indent=1, default=float))
    del sd
    ok, out = child(["build", "--layer", 0], C.LOGS / "B_build_L00.log")
    if not ok:
        sys.exit(f"build failed: {out}")
    mc = C.TMP / "build_00" / "T5Layer00.mlmodelc"
    ok, out = child(["ane", "--layer", 0, "--model", mc], C.LOGS / "B_ane_L00.log")
    if not ok:
        sys.exit(f"ane failed: {out}")
    ane = json.loads((ldir(0) / "ane.json").read_text())
    old = json.loads((L0.L0 / "ane_l0_stage.json").read_text())
    cmp = {g: dict(G2_old=[old["G2_ane_vs_fp32_same_int8"][g]["e_upd_all"], old["G2_ane_vs_fp32_same_int8"][g]["e_upd_normal"]],
                   G2_new=[ane["G2_ane_vs_fp32_same_int8"][g]["e_upd_all"], ane["G2_ane_vs_fp32_same_int8"][g]["e_upd_normal"]],
                   G3_old=[old["G3_ane_vs_hf"][g]["e_upd_all"], old["G3_ane_vs_hf"][g]["e_upd_normal"]],
                   G3_new=[ane["G3_ane_vs_hf"][g]["e_upd_all"], ane["G3_ane_vs_hf"][g]["e_upd_normal"]]) for g in L0.GROUPS}
    (ldir(0) / "rebuild_vs_partA.json").write_text(json.dumps(cmp, indent=1))
    C.plog(f"B1 L00 rebuild vs Part A: {json.dumps(cmp)}")


# ============================================================================ per-layer loop (B2)
def layer_tensors(L):
    rows = []
    for sh in (1, 2, 3):
        for line in (C.RES / "index" / f"text_encoder__model-0000{sh}-of-00003.safetensors.tsv").read_text().splitlines()[1:]:
            n, dt, shp, s, e = line.split("\t")
            if n.startswith(f"encoder.block.{L}."):
                rows.append((n[len(f"encoder.block.{L}."):], sh, dt, json.loads(shp), int(s), int(e)))
    assert sorted(r[0] for r in rows) == sorted(T.SUBS), rows
    assert sum(r[5] - r[4] for r in rows) == LAYER_BYTES
    return rows


def fetch_layer(L):
    import wan22_http as H
    rows = layer_tensors(L)
    raw, t0 = {}, time.time()
    spans = {}
    for r in rows:
        spans.setdefault(r[1], []).append(r)
    for sh, rs in spans.items():
        lo, hi = min(r[4] for r in rs), max(r[5] for r in rs)
        assert sum(r[5] - r[4] for r in rs) == hi - lo, "non-contiguous span"
        buf = np.empty(hi - lo, np.uint8)
        url = H.url_of(C.TE[sh - 1])
        for s in range(lo, hi, 64 << 20):
            e = min(hi, s + (64 << 20))
            buf[s - lo:e - lo] = np.frombuffer(H.get_range(url, BASES[sh] + s, BASES[sh] + e - 1, "range"), np.uint8)
        for r in rs:
            assert r[2] == "BF16"
            raw[r[0]] = buf[r[4] - lo:r[5] - lo].view(np.uint16).reshape(r[3])
    C.plog(f"B fetch L{L:02d}: {LAYER_BYTES} bytes, shards {sorted(spans)}, {time.time() - t0:.1f}s")
    return raw


def hf_forward(blk, h, dtype=None):
    import torch
    x = torch.from_numpy(np.ascontiguousarray(h))[None]
    m = torch.zeros(1, 1, 1, h.shape[0])
    if dtype is not None:
        x, m = x.to(dtype), m.to(dtype)
    return blk(x, attention_mask=m)[0][0].float().numpy()


def process_layer(L, cfg, P):
    import torch
    torch.set_grad_enabled(False)
    s = status(L)
    if s.get("done"):
        C.plog(f"B L{L:02d}: done, skipped")
        return True
    if C.free_gb() < 16:
        C.plog(f"B STOP before L{L:02d}: free disk {C.free_gb()} GB")
        return False
    h_in = [ref_in(L, p["name"]).astype(np.float32) for p in P]
    raw = None
    enc = json.loads((C.RES / "embeds" / "encode_report.json").read_text())["layers"][L]
    if not s.get("saved"):
        if (C.P4 / "ctl" / "stop_before_fetch").exists():
            C.plog(f"B L{L:02d}: stop_before_fetch present, stopping before the fetch")
            return False
        if s.get("fetch_started"):
            C.plog(f"B STOP L{L:02d}: fetched earlier but refs/q8 not saved; a second read needs approval")
            return False
        set_status(L, fetch_started=True)
        raw = fetch_layer(L)
        t0 = time.time()
        blk = T.hf_block(cfg, L0.sd_fp32(raw))          # the temporary fp32 dict is freed after loading
        (REFD / f"{L:02d}").mkdir(parents=True, exist_ok=True)
        outs = []
        for p, h in zip(P, h_in):
            o = hf_forward(blk, h)
            np.save(REFD / f"{L:02d}" / f"{p['name']}.npy", o.astype(np.float32))
            outs.append(o)
        L0.save_q8(q8_path(L), {k: v for k, v in blk.state_dict().items()}, dict(R_in=RVAL, R=RVAL, prefolded=True),
                   f"layer {L}, no equalisation")
        del blk
        chk = {pp: [float(np.abs(outs[i]).max()), enc[f"{pp}_fastvideo_maxabs"]] for i, pp in
               enumerate(p["name"] for p in P) if pp in ("p0", "p1")}
        set_status(L, saved=True, ref_q8_saved_s=round(time.time() - t0, 1), check_p0_p1_maxabs=chk)
        C.plog(f"B L{L:02d}: refs + q8 saved ({time.time() - t0:.1f}s); p0/p1 max|h| vs encode_report {chk}")
    h_out = [ref_out(L, p["name"]).astype(np.float64) for p in P]
    sims = json.loads((ldir(L) / "sims.json").read_text()) if (ldir(L) / "sims.json").exists() else {}
    try:
        # ---- chain (ii): HF bf16 (needs raw weights)
        if not status(L).get("chain_ii"):
            t0 = time.time()
            src2 = "raw weights" if raw is not None else "dequantised q8 weights (raw weights lost after a crash)"
            bb = T.hf_block(cfg, L0.sd_fp32(raw) if raw is not None else
                            {k: v.clone() for k, v in L0.load_q8(q8_path(L))[0].items()}).to(torch.bfloat16)
            (CH2 / f"{L:02d}").mkdir(parents=True, exist_ok=True)
            # torch's bf16 linear runs single-threaded here: the independent prompts run in a thread pool
            from concurrent.futures import ThreadPoolExecutor

            def one(p):
                with torch.no_grad():                    # grad mode is thread-local
                    x = np.load(CH2 / f"{L - 1:02d}" / f"{p['name']}.npy")
                    np.save(CH2 / f"{L:02d}" / f"{p['name']}.npy", hf_forward(bb, x, torch.bfloat16).astype(np.float32))
            with ThreadPoolExecutor(8) as ex:
                list(ex.map(one, P))
            del bb
            set_status(L, chain_ii=True, chain_ii_s=round(time.time() - t0, 1), chain_ii_source=src2)
        # ---- statistics + knobs
        if not (ldir(L) / "knobs.json").exists():
            t0 = time.time()
            src = "raw" if raw is not None else "int8 (q8) after resume"
            sd = L0.sd_fp32(raw) if raw is not None else L0.load_q8(q8_path(L))[0]
            st = layer_stats(cfg, sd, h_in, P, q8_path(L))
            del sd
            save_stats(L, st, src)
            z = np.load(q8_path(L))
            kn = choose_knobs(L, st["bound"], st["chmax"], {k: z[f"{k}_s"] for k in GROUP_OF}, st["max_score"])
            kn["range"] = range_report(kn, st)
            (ldir(L) / "knobs.json").write_text(json.dumps(kn, indent=1, default=float))
            C.plog(f"B L{L:02d} stats ({src}, {time.time() - t0:.0f}s): max|out| {st['max_out']:.0f} score {st['max_score']:.1f} "
                   f"o {st['max_o']:.0f} d {st['max_d']:.0f} f {st['max_f']:.1f} u0 {st['max_u0']:.1f} u1 {st['max_u1']:.1f} "
                   f"bounds log2 { {k: round(v, 2) for k, v in st['bound_log2'].items()} }; knobs a1 {kn['a1']} a2 {kn['a2']} "
                   f"ao {kn['ao']} e {kn['e']} rows {kn['rows_rescaled']} score_shift {kn['score_shift']} {kn['notes']}")
        kn = json.loads((ldir(L) / "knobs.json").read_text())
        spec = knobs_to_spec(kn)
        # ---- G1 with raw weights (scaled graph incl. knobs) vs HF
        if "G1" not in sims:
            if raw is not None:
                sp = dict(spec, prefolded=False)
                sims["G1"] = metrics(P, h_in, h_out, sim_stage(cfg, L0.sd_fp32(raw), sp, h_in))
            else:
                sims["G1"] = None
                sims["G1_note"] = "not computed: raw weights unavailable after a resume"
            (ldir(L) / "sims.json").write_text(json.dumps(sims, indent=1, default=float))
        # ---- int8 simulation (q8) vs HF
        if "sim_int8" not in sims:
            sdq = L0.load_q8(q8_path(L))[0]
            sims["sim_int8"] = metrics(P, h_in, h_out, sim_stage(cfg, sdq, spec, h_in))
            (ldir(L) / "sims.json").write_text(json.dumps(sims, indent=1, default=float))
            del sdq
        worst = max(sims["sim_int8"][g]["e_upd_normal"] for g in L0.GROUPS)
        if worst > 0.01 and "equalisation" not in sims:
            C.plog(f"B L{L:02d}: int8 simulation e_upd_normal {worst:.4f} > 1% -> equalisation search needed "
                   f"({'raw weights in RAM' if raw is not None else 'raw weights NOT available'})")
            if raw is None:
                return False
            # automatic equalisation search with the raw weights in RAM (t5_eq_ctl.py); continue with the better variant
            GG = dict(G=dict(raw=raw, cfg=cfg, P=P, L=L, h_in=h_in, h_out=h_out, spec=spec, sims=sims), np=np, C=C, T=T,
                      L0=L0, M=sys.modules[__name__], json=json)
            eqf = Path(__file__).resolve().parent / "t5_eq_ctl.py"
            exec(compile(eqf.read_text(), str(eqf), "exec"), GG)
            sims = json.loads((ldir(L) / "sims.json").read_text())
            kn = json.loads((ldir(L) / "knobs.json").read_text())
            spec = knobs_to_spec(kn)
        C.plog(f"B L{L:02d} G1 {None if sims['G1'] is None else {g: sims['G1'][g]['e_upd_all'] for g in L0.GROUPS}} "
               f"int8 sim {{g: [all, normal]}} { {g: [round(sims['sim_int8'][g]['e_upd_all'], 5), round(sims['sim_int8'][g]['e_upd_normal'], 5)] for g in L0.GROUPS} }")
    except Exception:
        C.plog(f"B L{L:02d}: EXCEPTION in the raw-weight section\n{traceback.format_exc()}")
        if raw is not None:
            control_loop(dict(raw=raw, cfg=cfg, P=P, L=L, h_in=h_in, h_out=h_out, sims=sims),
                         C.P4 / "ctl" / f"layer{L:02d}.json")
        return False
    finally:
        raw = None                     # raw weights released here
    # ---- chain (i): stage graph fp32 with int8 weights, free-running from the quantised embedding rows
    if not status(L).get("chain_i"):
        sdq = L0.load_q8(q8_path(L))[0]
        xs = [np.load(CH1 / f"{L - 1:02d}" / f"{p['name']}.npy") for p in P]
        outs = sim_stage(cfg, sdq, spec, xs)
        del sdq
        (CH1 / f"{L:02d}").mkdir(parents=True, exist_ok=True)
        for p, o in zip(P, outs):
            np.save(CH1 / f"{L:02d}" / f"{p['name']}.npy", o.astype(np.float32))
        set_status(L, chain_i=True)
    # ---- build + ANE
    name = f"T5Layer{L:02d}"
    mc = C.TMP / f"build_{L:02d}" / f"{name}.mlmodelc"
    if not (C.STAGE / f"{name}.mlmodelc").exists():
        if not mc.exists():
            ok, out = child(["build", "--layer", L], C.LOGS / f"B_build_L{L:02d}.log")
            if not ok:
                C.plog(f"B STOP L{L:02d}: build failed {out}")
                return False
        b = json.loads((mc.parent / f"{name}.build.json").read_text())
        if not (b["all_int8_identical"] and b["all_scales_carry_s"] and b["vector_post_mul_for_rescaled"]):
            C.plog(f"B STOP L{L:02d}: build checks failed")
            return False
        ok, out = child(["ane", "--layer", L, "--model", mc], C.LOGS / f"B_ane_L{L:02d}.log")
        if not ok:
            C.plog(f"B STOP L{L:02d}: ane failed {out}")
            return False
        ane = json.loads((ldir(L) / "ane.json").read_text())
        g = gates(L, sims, ane)
        set_status(L, gates=g)
        if not all(g.values()):
            C.plog(f"B STOP L{L:02d}: gate failed {g}")
            return False
        shutil.move(str(mc), str(C.STAGE / f"{name}.mlmodelc"))
        shutil.move(str(mc.parent / f"{name}.build.json"), str(C.STAGE / f"{name}.build.json"))
        mc.parent.rmdir()
    set_status(L, done=True)
    C.plog(f"B L{L:02d}: done, installed {name}; free disk {C.free_gb()} GB")
    return True


def control_loop(G, ctl, seconds=3600):
    """Keep the raw weights of this layer in RAM; {"seq": k, "exec": FILE} runs FILE with G in scope."""
    ctl.parent.mkdir(parents=True, exist_ok=True)
    done, t0 = set(), time.time()
    C.plog(f"B control loop (raw weights in RAM): write {ctl} as {{\"seq\": k, \"exec\": FILE}} or {{\"exit\": true}}")
    while time.time() - t0 < seconds:
        (ctl.parent / f"{ctl.stem}_heartbeat").write_text(time.strftime("%F %T"))
        if ctl.exists():
            try:
                c = json.loads(ctl.read_text())
            except Exception:
                c = {}
            if c.get("exit"):
                C.plog("B control loop: exit requested")
                return
            if "seq" in c and c["seq"] not in done:
                done.add(c["seq"])
                log = ctl.parent / f"{ctl.stem}_{c['seq']}.log"
                try:
                    GG = dict(G=G, np=np, C=C, T=T, L0=L0, M=sys.modules[__name__], json=json)
                    exec(compile(Path(c["exec"]).read_text(), c["exec"], "exec"), GG)
                    log.write_text("ok\n" + str(GG.get("RESULT", "")))
                except Exception:
                    log.write_text(traceback.format_exc())
        time.sleep(5)
    C.plog("B control loop: timeout")


def cmd_run(a):
    import torch
    torch.set_num_threads(8)
    cfg = T.hf_config()
    P = L0.prompts()
    for L in range(a.start, a.end + 1):
        try:
            ok = process_layer(L, cfg, P)
        except Exception:
            C.plog(f"B L{L:02d}: EXCEPTION\n{traceback.format_exc()}")
            ok = False
        if not ok:
            C.plog(f"B loop stopped at layer {L}")
            sys.exit(2)
    C.plog(f"B loop {a.start}..{a.end} finished")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("rebuild0")
    c = sp.add_parser("build")
    c.add_argument("--layer", type=int, required=True)
    c.add_argument("--out", default="")
    c = sp.add_parser("ane")
    c.add_argument("--layer", type=int, required=True)
    c.add_argument("--model", required=True)
    c.add_argument("--tag", default="")
    c = sp.add_parser("run")
    c.add_argument("--from", dest="start", type=int, default=1)
    c.add_argument("--to", dest="end", type=int, default=23)
    a = ap.parse_args()
    {"rebuild0": cmd_rebuild0, "build": cmd_build, "ane": cmd_ane, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
