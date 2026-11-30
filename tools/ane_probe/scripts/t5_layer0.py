#!/usr/bin/env python3
"""Phase 4 / A6: umT5 encoder layer 0 -> T5Layer00.mlmodelc, validated teacher-forced against HF UMT5Block.

  t5_layer0.py hold      (background, no memory-killing watchdog; ~1.5 GB) ONE fetch of encoder.block.0 (386 MB,
                         RAM only), then: HF fp32 reference for all prompts, statistics, fp32 simulations (G1 algebra,
                         int8 fake-quant, equalisation search, table error, bf16 estimate), int8 weights ->
                         phase4/q8/layer00*.npz; then polls phase4/ctl/layer00.json for an hour
                         ({"seq": k, "exec": FILE} runs FILE with the raw weights in scope, {"exit": true} ends).
  t5_layer0.py build --q8 F --spec J --name N --out DIR    (child, no raw weights) stage from int8 -> convert ->
                         int8 (checked identical to F) -> compile; model.mil op census -> DIR/N.build.json
  t5_layer0.py ane --model MC --q8 F --spec J --tag T      (child) all prompts teacher-forced on the ANE (one load),
                         G2 (vs the same graph in fp32 with the same int8), G3 (vs HF), G4 -> phase4/layer00/ane_T.json
Raw weights (bf16/fp32) are never written; q8 files hold int8 data + fp32 per-row scales of the 7 linears, and the
small tensors (2 norm gains, 32x64 position-bias table) in fp16 (the form they take inside the compiled stage).
"""
import argparse, json, math, sys, time, traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_common as C  # noqa: E402
import t5_stage as T  # noqa: E402

L0 = C.P4 / "layer00"
Q8 = C.P4 / "q8"
REF = L0 / "ref"
BASE = 9656
SPAN = (0, 385896448)            # encoder.block.0.* is one contiguous span of shard 1 (index tsv)
GROUPS = ("cal", "test", "p01")


def prompts():
    return json.loads((C.P4 / "prompts.json").read_text())["prompts"]


def index_block0():
    rows = {}
    for line in (C.RES / "index" / "text_encoder__model-00001-of-00003.safetensors.tsv").read_text().splitlines()[1:]:
        n, dt, shp, s, e = line.split("\t")
        if n.startswith("encoder.block.0."):
            rows[n[len("encoder.block.0."):]] = (dt, json.loads(shp), int(s), int(e))
    assert sorted(rows) == sorted(T.SUBS), sorted(rows)
    assert min(r[2] for r in rows.values()) == SPAN[0] and max(r[3] for r in rows.values()) == SPAN[1]
    return rows


def embed_rows_exact():
    z = np.load(C.P4 / "embed" / "rows_exact.npz")
    return {int(i): r for i, r in zip(z["ids"], z["rows"])}


def embed_rows_q8(ids):
    """Rows as decoded from the stage-folder lookup file (t5_embed.json format: int8 + row scale + fp16 fallback rows)."""
    meta = json.loads((C.STAGE / "t5_embed.json").read_text())
    V, Dm = meta["vocab"], meta["dim"]
    q = np.memmap(C.STAGE / "t5_embed.int8", np.int8, "r", shape=(V, Dm))
    s = np.fromfile(C.STAGE / "t5_embed_rowscale.f32", np.float32)
    fbi = np.fromfile(C.STAGE / "t5_embed_fallback_ids.i32", np.int32)
    fbr = np.fromfile(C.STAGE / "t5_embed_fallback_rows.f16", np.float16).reshape(len(fbi), Dm)
    pos = {int(i): k for k, i in enumerate(fbi)}
    out = {}
    for i in sorted(set(ids)):
        out[i] = fbr[pos[i]].astype(np.float32) if i in pos else q[i].astype(np.float32) * s[i]
    return out


def quantise_rows(w):
    """Per-output-row symmetric int8 (my quantiser): s = max|w_i| / 127 (fp32), q = clip(rint(w / s)).
    The stage is built from q * s, which coremltools re-quantises to the same q (checked in `build`)."""
    w = np.asarray(w, np.float32)
    s = (np.abs(w).max(1) / 127.0).astype(np.float32)
    s[s == 0] = 1.0
    q = np.clip(np.rint(w / s[:, None]), -127, 127).astype(np.int8)
    return q, s


def save_q8(path, sd, spec, note):
    """sd: block state dict with the equalisation already folded (fp32 tensors)."""
    arrs = {}
    for k, sub in T.LIN.items():
        q, s = quantise_rows(sd[sub].numpy())
        arrs[f"{k}_q"], arrs[f"{k}_s"] = q, s
    arrs["g1"] = sd[T.SUBS[5]].numpy().astype(np.float16)
    arrs["g2"] = sd[T.SUBS[9]].numpy().astype(np.float16)
    arrs["rel_bias"] = sd[T.SUBS[4]].numpy().astype(np.float16)
    np.savez(path, **arrs, spec=json.dumps(spec), note=note)
    return path


def load_q8(path):
    """-> (block state dict of dequantised fp32 tensors (prefolded), spec dict)."""
    import torch
    z = np.load(path)
    sd = {}
    for k, sub in T.LIN.items():
        sd[sub] = torch.from_numpy(z[f"{k}_q"].astype(np.float32) * z[f"{k}_s"][:, None])
    sd[T.SUBS[5]] = torch.from_numpy(z["g1"].astype(np.float32))
    sd[T.SUBS[9]] = torch.from_numpy(z["g2"].astype(np.float32))
    sd[T.SUBS[4]] = torch.from_numpy(z["rel_bias"].astype(np.float32))
    return sd, json.loads(str(z["spec"]))


def fold_equalisation(sd, c):
    """Return a new sd with c = dict(c_att, c_o, c_ff, c_wo) (torch vectors or None) folded into gains / rows."""
    import torch
    o = {k: v.clone() for k, v in sd.items()}
    one = lambda n: torch.ones(n)  # noqa: E731
    ca = c.get("c_att") if c.get("c_att") is not None else one(C.D)
    co = c.get("c_o") if c.get("c_o") is not None else one(C.D)
    cf = c.get("c_ff") if c.get("c_ff") is not None else one(C.D)
    cw = c.get("c_wo") if c.get("c_wo") is not None else one(C.DFF)
    o[T.SUBS[5]] = sd[T.SUBS[5]] * ca
    for s in (T.SUBS[0], T.SUBS[1]):
        o[s] = sd[s] / ca
    o[T.SUBS[2]] = sd[T.SUBS[2]] / ca / co[:, None]
    o[T.SUBS[3]] = sd[T.SUBS[3]] * co
    o[T.SUBS[9]] = sd[T.SUBS[9]] * cf
    o[T.SUBS[6]] = sd[T.SUBS[6]] / cf
    o[T.SUBS[7]] = sd[T.SUBS[7]] / cf / cw[:, None]
    o[T.SUBS[8]] = sd[T.SUBS[8]] * cw
    return o


def run_stage(st, h_ins, R):
    """st: torch stage (S=256); h_ins: list of [L,D] true-scale arrays -> list of true-scale outputs [L,D]."""
    import torch
    outs = []
    for h in h_ins:
        L = h.shape[0]
        ins = T.stage_inputs(h, L, R)
        o = st(*[torch.from_numpy(ins[k]) for k in ("hidden", "key_bias", "row_mask")])[0, :L].numpy() * R
        outs.append(o.astype(np.float64))
    return outs


def group_metrics(P, h_in, h_out, h_hat, R=None):
    r = {}
    for g in GROUPS:
        idx = [i for i, p in enumerate(P) if p["group"] == g]
        r[g] = C.layer_metrics([h_in[i] for i in idx], [h_out[i] for i in idx], [h_hat[i] for i in idx], R=R)
    return r


def brief(m):
    return {g: {k: (round(v, 7) if isinstance(v, float) else v) for k, v in m[g].items() if k != "massive_channels"}
            for g in m}


# ============================================================================ hold (raw weights in RAM)
def fetch_block0():
    import torch
    import wan22_http as H
    idx = index_block0()
    n = SPAN[1] - SPAN[0]
    buf = np.empty(n, np.uint8)
    url = H.url_of(C.TE[0])
    t0 = time.time()
    for s in range(0, n, 64 << 20):
        e = min(n, s + (64 << 20))
        buf[s:e] = np.frombuffer(H.get_range(url, BASE + SPAN[0] + s, BASE + SPAN[0] + e - 1, "range"), np.uint8)
    C.plog(f"A6 fetch block 0: {n} bytes in {time.time() - t0:.1f}s")
    raw = {}
    for k, (dt, shp, s, e) in idx.items():
        assert dt == "BF16"
        raw[k] = buf[s:e].view(np.uint16).reshape(shp)       # views into buf (bf16 bits)
    return buf, raw


def sd_fp32(raw):
    import torch
    return {k: torch.from_numpy((v.astype(np.uint32) << 16).view(np.float32).copy()) for k, v in raw.items()}


def hold_pipeline(G):
    import torch
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    P = G["P"]
    cfg = T.hf_config()
    sd = sd_fp32(G["raw"])
    G["sd"] = sd
    emb = embed_rows_exact()
    h_in = [np.stack([emb[i] for i in p["ids"]]).astype(np.float32) for p in P]
    G["h_in"] = h_in
    REF.mkdir(parents=True, exist_ok=True)
    # ---- HF reference (strict load), real tokens only
    blk = T.hf_block(cfg, sd)
    t0 = time.time()
    h_out = []
    for p, h in zip(P, h_in):
        L = h.shape[0]
        o = blk(torch.from_numpy(h)[None], attention_mask=torch.zeros(1, 1, 1, L))[0][0].numpy()
        h_out.append(o.astype(np.float32))
        np.save(REF / f"{p['name']}_in.npy", h)
        np.save(REF / f"{p['name']}_out.npy", o.astype(np.float32))
    G["h_out"] = h_out
    t_ref = time.time() - t0
    rep = dict(hf_reference=dict(seconds=round(t_ref, 1),
                                 max_abs_after_layer0={p["name"]: float(np.abs(o).max()) for p, o in zip(P, h_out)},
                                 max_abs_input={p["name"]: float(np.abs(h).max()) for p, h in zip(P, h_in)}))
    old = json.loads((C.RES / "embeds" / "encode_report.json").read_text())["layers"][0]
    rep["hf_reference"]["check_p0_p1"] = dict(
        p0=[rep["hf_reference"]["max_abs_after_layer0"]["p0"], old["p0_fastvideo_maxabs"]],
        p1=[rep["hf_reference"]["max_abs_after_layer0"]["p1"], old["p1_fastvideo_maxabs"]])
    C.plog(f"A6 HF reference {t_ref:.1f}s; p0/p1 max|h| after layer 0: {rep['hf_reference']['check_p0_p1']}")
    G["rep"] = rep
    save_rep(G)
    del blk
    # ---- statistics on the stage graph with raw weights (R = 1024, no input scaling)
    stats_step(G, cfg)
    save_rep(G)
    # ---- G1: scaled graph with raw weights (fp32) vs HF
    R = 1024.0
    st = T.build_stage(cfg, sd, dict(R_in=R, R=R))
    t0 = time.time()
    hat = run_stage(st, h_in, R)
    rep["G1_algebra_raw_fp32"] = brief(group_metrics(P, h_in, h_out, hat, R))
    rep["G1_algebra_raw_fp32"]["seconds"] = round(time.time() - t0, 1)
    C.plog(f"A6 G1 {json.dumps(rep['G1_algebra_raw_fp32'])}")
    del st
    save_rep(G)
    # ---- weight statistics + quantisation error per linear (fake quant, real inputs) and equalisation search
    quant_step(G, cfg)
    save_rep(G)
    # ---- table error: HF layer on the quantised embedding rows
    try:
        qe = embed_rows_q8([i for p in P for i in p["ids"]])
        hq = [np.stack([qe[i] for i in p["ids"]]).astype(np.float32) for p in P]
        blk = T.hf_block(cfg, sd)
        oq = [blk(torch.from_numpy(h)[None], attention_mask=torch.zeros(1, 1, 1, h.shape[0]))[0][0].numpy().astype(np.float64)
              for h in hq]
        rep["sim_table_error_hf_on_q8_rows"] = brief(group_metrics(P, h_in, h_out, oq))
        rep["table_input_rel_error"] = {g: C.rel(np.concatenate([hq[i] for i, p in enumerate(P) if p["group"] == g]),
                                                 np.concatenate([h_in[i] for i, p in enumerate(P) if p["group"] == g]))
                                        for g in GROUPS}
        # bf16 inference estimate: the HF block run in torch bfloat16 (weights and activations bf16)
        bb = T.hf_block(cfg, sd).to(torch.bfloat16)
        ob = [bb(torch.from_numpy(h)[None].to(torch.bfloat16),
                 attention_mask=torch.zeros(1, 1, 1, h.shape[0], dtype=torch.bfloat16))[0][0].float().numpy().astype(np.float64)
              for h in h_in]
        rep["sim_bf16_torch_cpu_estimate"] = brief(group_metrics(P, h_in, h_out, ob))
        del blk, bb
        C.plog(f"A6 table error {json.dumps(rep['sim_table_error_hf_on_q8_rows'])}; bf16 {json.dumps(rep['sim_bf16_torch_cpu_estimate'])}")
    except Exception:
        C.plog(f"A6 table/bf16 sims FAILED:\n{traceback.format_exc()}")
    save_rep(G)


def save_rep(G):
    L0.mkdir(parents=True, exist_ok=True)
    (L0 / "hold_report.json").write_text(json.dumps(G["rep"], indent=1, default=float))


def int_bound(q, x):
    """max over tokens of sum_j |q_ij| |x_j| per output row (integer-domain partial-sum bound) -> [out]."""
    aq = np.abs(q.astype(np.float32))
    b = np.zeros(q.shape[0])
    for xi in x:                                   # xi [L, in]
        b = np.maximum(b, (np.abs(xi) @ aq.T).max(0))
    return b


def stats_step(G, cfg):
    import torch
    P, sd, h_in = G["P"], G["sd"], G["h_in"]
    R = 1024.0
    st = T.build_stage(cfg, sd, dict(R_in=R, R=R))
    taps = {k: [] for k in ("lin_in_qkv", "q", "k", "v", "scores", "lin_in_o", "o", "lin_in_wi", "u0", "u1", "lin_in_wo", "d", "hm")}
    cal = [i for i, p in enumerate(P) if p["group"] == "cal"]
    for i, (p, h) in enumerate(zip(P, h_in)):
        L = h.shape[0]
        ins = T.stage_inputs(h, L, R)
        t = st.taps(*[torch.from_numpy(ins[k]) for k in ("hidden", "key_bias", "row_mask")])
        for k in taps:
            v = t[k][0]
            v = v[:, :L, :L] if k == "scores" else v[:L]
            taps[k].append(v.numpy())
    del st
    S = {}
    names = [p["name"] for p in P]

    def where_max(arrs, idx):
        best = (-1, None)
        for i in idx:
            a = np.abs(arrs[i])
            j = np.unravel_index(a.argmax(), a.shape)
            if a[j] > best[0]:
                best = (float(a[j]), (names[i], [int(x) for x in j]))
        return best

    allidx = list(range(len(P)))
    for k, arrs in taps.items():
        if k == "scores":
            S[k] = dict(max_all=where_max(arrs, allidx), max_cal=where_max(arrs, cal),
                        per_prompt_max={names[i]: float(np.abs(arrs[i]).max()) for i in allidx})
            continue
        chmax_cal = np.max([np.abs(a).max(0) for a in (arrs[i] for i in cal)], 0)
        chmax_all = np.max([np.abs(a).max(0) for a in arrs], 0)
        top = np.argsort(-chmax_all)[:8]
        S[k] = dict(max_all=where_max(arrs, allidx), max_cal=float(chmax_cal.max()),
                    top8_channels_all=[[int(c), float(chmax_all[c])] for c in top],
                    median_channel_max_all=float(np.median(chmax_all)),
                    rms_all=float(np.sqrt(np.mean(np.concatenate([a.ravel() ** 2 for a in arrs])))))
        np.save(L0 / f"chmax_{k}.npy", np.stack([chmax_cal, chmax_all]))
    # residual stream
    S["h_in"] = dict(max_all=where_max(h_in, allidx), top8=[[int(c), float(v)] for c, v in
                     zip(*(lambda m: (np.argsort(-m)[:8], np.sort(m)[::-1][:8]))(np.max([np.abs(a).max(0) for a in h_in], 0)))])
    S["h_out"] = dict(max_all=where_max(G["h_out"], allidx), top8=[[int(c), float(v)] for c, v in
                      zip(*(lambda m: (np.argsort(-m)[:8], np.sort(m)[::-1][:8]))(np.max([np.abs(a).max(0) for a in G["h_out"]], 0)))])
    # integer-domain accumulator bounds per linear (with this graph's actual linear inputs, no input scaling)
    lin_in = dict(q="lin_in_qkv", k="lin_in_qkv", v="lin_in_qkv", o="lin_in_o", wi0="lin_in_wi", wi1="lin_in_wi", wo="lin_in_wo")
    B = {}
    for k, sub in T.LIN.items():
        q, s = quantise_rows(sd[sub].numpy())
        b = int_bound(q, taps[lin_in[k]])
        b_cal = int_bound(q, [taps[lin_in[k]][i] for i in cal])
        B[k] = dict(max_all=float(b.max()), max_cal=float(b_cal.max()), argmax_row=int(b.argmax()),
                    over_2p21_fraction=float((b > 2 ** 21).mean()), log2_max=float(np.log2(b.max())))
    S["int_partial_sum_bound"] = B
    # weights
    W = {}
    for k, sub in T.LIN.items():
        w = sd[sub].numpy()
        aw = np.abs(w)
        rowmax, rowrms = aw.max(1), np.sqrt((w * w).mean(1))
        colmax = aw.max(0)
        W[k] = dict(max=float(aw.max()), row_crest_median=float(np.median(rowmax / rowrms)),
                    row_crest_max=float((rowmax / rowrms).max()), worst_rows=[int(r) for r in np.argsort(-(rowmax / rowrms))[:5]],
                    col_max_top5=[[int(c), float(colmax[c])] for c in np.argsort(-colmax)[:5]])
    W["g1"] = dict(min=float(sd[T.SUBS[5]].min()), max=float(sd[T.SUBS[5]].max()))
    W["g2"] = dict(min=float(sd[T.SUBS[9]].min()), max=float(sd[T.SUBS[9]].max()))
    W["rel_bias"] = dict(min=float(sd[T.SUBS[4]].min()), max=float(sd[T.SUBS[4]].max()))
    S["weights"] = W
    G["rep"]["stats"] = S
    G["taps_inputs"] = {k: taps[k] for k in ("lin_in_qkv", "lin_in_o", "lin_in_wi", "lin_in_wo")}
    C.plog(f"A6 stats: scores {S['scores']['max_all']}, |f| {S['lin_in_wo']['max_all']}, u0 {S['u0']['max_all']}, "
           f"u1 {S['u1']['max_all']}, int bounds {json.dumps({k: round(v['log2_max'], 2) for k, v in B.items()})}")


def quant_step(G, cfg):
    """Fake-quant simulations (fp32) + equalisation search on the calibration prompts; save q8 files."""
    import torch
    P, sd, h_in, h_out = G["P"], G["sd"], G["h_in"], G["h_out"]
    R = 1024.0
    rep = G["rep"]
    cal = [i for i, p in enumerate(P) if p["group"] == "cal"]

    def fq(sdx):
        o = dict(sdx)
        for sub in T.LIN.values():
            q, s = quantise_rows(sdx[sub].numpy())
            o[sub] = torch.from_numpy(q.astype(np.float32) * s[:, None])
        return o

    def sim(sdx, idx=None):
        st = T.build_stage(cfg, fq(sdx), dict(R_in=R, R=R, prefolded=True))
        ii = idx if idx is not None else list(range(len(P)))
        hat = run_stage(st, [h_in[i] for i in ii], R)
        full = [None] * len(P)
        for i, h in zip(ii, hat):
            full[i] = h
        return full

    def cal_metric(full):
        return C.layer_metrics([h_in[i] for i in cal], [h_out[i] for i in cal], [full[i] for i in cal])

    # per-linear quantisation error on real inputs (output rel error of that linear only)
    lin_in = dict(q="lin_in_qkv", k="lin_in_qkv", v="lin_in_qkv", o="lin_in_o", wi0="lin_in_wi", wi1="lin_in_wi", wo="lin_in_wo")
    per = {}
    for k, sub in T.LIN.items():
        w = sd[sub].numpy().astype(np.float64)
        q, s = quantise_rows(w)
        wq = q.astype(np.float64) * s[:, None]
        X = np.concatenate([G["taps_inputs"][lin_in[k]][i] for i in cal]).astype(np.float64)
        y, yq = X @ w.T, X @ wq.T
        err = yq - y
        # input-channel attribution of the error energy: sum_i (dW_ij x_j)^2 summed over tokens ~ ||x_j||^2 ||dW_:j||^2
        dW = wq - w
        attr = (X * X).sum(0) * (dW * dW).sum(0)
        topc = np.argsort(-attr)[:8]
        per[k] = dict(rel_out_err=float(np.linalg.norm(err) / np.linalg.norm(y)),
                      top8_input_channel_share=float(attr[topc].sum() / attr.sum()),
                      top8_input_channels=[int(c) for c in topc])
    rep["quant_per_linear_cal"] = per
    C.plog(f"A6 per-linear int8 error (cal): {json.dumps({k: [round(v['rel_out_err'], 5), round(v['top8_input_channel_share'], 3)] for k, v in per.items()})}")
    base = sim(sd)
    rep["sim_int8_fakequant_vs_hf"] = brief(group_metrics(P, h_in, h_out, base, R))
    C.plog(f"A6 int8 fake-quant vs HF: {json.dumps(rep['sim_int8_fakequant_vs_hf'])}")
    G["fq_base"] = base
    Q8.mkdir(parents=True, exist_ok=True)
    save_q8(Q8 / "layer00_noeq.npz", sd, dict(R_in=R, R=R, prefolded=True), "no equalisation")
    # equalisation search (SmoothQuant/AWQ style, c_j = xmax_j^a / wmax_j^(1-a), normalised to geometric mean 1)
    xm = {k: np.max([np.abs(G["taps_inputs"][k][i]).max(0) for i in cal], 0) for k in ("lin_in_qkv", "lin_in_o", "lin_in_wi", "lin_in_wo")}
    groups = dict(c_att=("lin_in_qkv", ["q", "k", "v"]), c_o=("lin_in_o", ["o"]), c_ff=("lin_in_wi", ["wi0", "wi1"]),
                  c_wo=("lin_in_wo", ["wo"]))

    def cvec(gname, alpha):
        tap, lins = groups[gname]
        wmax = np.max([np.abs(sd[T.LIN[l]].numpy()).max(0) for l in lins], 0)
        x = np.maximum(xm[tap], 1e-6 * xm[tap].max())
        c = x ** alpha / np.maximum(wmax, 1e-12) ** (1 - alpha)
        c = c / np.exp(np.mean(np.log(c)))
        return torch.from_numpy(c.astype(np.float32))

    m0 = cal_metric(base)
    search = dict(none=dict(e_upd_all=m0["e_upd_all"], e_upd_normal=m0["e_upd_normal"]))
    best = {}
    for gname in groups:
        cur = (m0["e_upd_all"], 0.0)
        for alpha in (0.25, 0.5, 0.75):
            sdx = fold_equalisation(sd, {gname: cvec(gname, alpha)})
            full = sim(sdx, cal)
            m = cal_metric(full)
            search[f"{gname}_a{alpha}"] = dict(e_upd_all=m["e_upd_all"], e_upd_normal=m["e_upd_normal"])
            C.plog(f"A6 eq search {gname} alpha {alpha}: e_upd_all {m['e_upd_all']:.5f} normal {m['e_upd_normal']:.5f} "
                   f"(none {m0['e_upd_all']:.5f} / {m0['e_upd_normal']:.5f})")
            if m["e_upd_all"] < cur[0] * 0.97:
                cur = (m["e_upd_all"], alpha)
        best[gname] = cur[1]
    rep["equalisation_search_cal"] = dict(search=search, chosen_alpha=best,
                                          rule="per group, alpha with the lowest cal e_upd_all if >= 3% better than none")
    cs = {g: (cvec(g, a) if a > 0 else None) for g, a in best.items()}
    if any(a > 0 for a in best.values()):
        sdx = fold_equalisation(sd, cs)
        eq = sim(sdx)
        rep["sim_int8_fakequant_eq_vs_hf"] = brief(group_metrics(P, h_in, h_out, eq, R))
        C.plog(f"A6 int8 fake-quant + equalisation {best} vs HF: {json.dumps(rep['sim_int8_fakequant_eq_vs_hf'])}")
        save_q8(Q8 / "layer00_eq.npz", sdx, dict(R_in=R, R=R, prefolded=True, alpha=best), f"equalisation {best}")
        np.savez(Q8 / "layer00_eq_cvecs.npz", **{g: c.numpy() for g, c in cs.items() if c is not None})
        chosen = "layer00_eq.npz" if rep["sim_int8_fakequant_eq_vs_hf"]["cal"]["e_upd_all"] < \
            rep["sim_int8_fakequant_vs_hf"]["cal"]["e_upd_all"] else "layer00_noeq.npz"
    else:
        chosen = "layer00_noeq.npz"
    import shutil
    shutil.copy(Q8 / chosen, Q8 / "layer00.npz")
    rep["q8_chosen"] = chosen
    C.plog(f"A6 q8 saved; chosen {chosen} -> {Q8 / 'layer00.npz'}")


def control_loop(G, ctl, seconds=3600):
    ctl.parent.mkdir(parents=True, exist_ok=True)
    done, t0 = set(), time.time()
    C.plog(f"A6 control loop: raw block-0 weights stay in RAM; write {ctl} as {{\"seq\": k, \"exec\": FILE}} or {{\"exit\": true}}")
    while time.time() - t0 < seconds:
        (ctl.parent / "layer00_heartbeat").write_text(time.strftime("%F %T"))
        if ctl.exists():
            try:
                c = json.loads(ctl.read_text())
            except Exception:
                c = {}
            if c.get("exit"):
                C.plog("A6 control loop: exit requested")
                return
            if "seq" in c and c["seq"] not in done:
                done.add(c["seq"])
                log = ctl.parent / f"layer00_{c['seq']}.log"
                try:
                    GG = dict(G=G, np=np, C=C, T=T, M=sys.modules[__name__], json=json)
                    exec(compile(Path(c["exec"]).read_text(), c["exec"], "exec"), GG)
                    log.write_text("ok\n" + str(GG.get("RESULT", "")))
                except Exception:
                    log.write_text(traceback.format_exc())
        time.sleep(5)
    C.plog("A6 control loop: timeout, exiting (raw weights released)")


def cmd_hold(a):
    G = dict(P=prompts(), rep={})
    if a.fake:                                   # pipeline test with random weights, no network
        sd = T.random_block_sd(T.hf_config(), seed=3)
        buf, raw = None, {k: (v.float().numpy().view(np.uint32) >> 16).astype(np.uint16) for k, v in sd.items()}
    else:
        buf, raw = fetch_block0()
    G["buf"], G["raw"] = buf, raw
    try:
        hold_pipeline(G)
    except Exception:
        C.plog(f"A6 hold pipeline FAILED (raw weights kept in RAM):\n{traceback.format_exc()}")
    control_loop(G, C.P4 / "ctl" / "layer00.json", seconds=a.ctl_seconds)


# ============================================================================ children (no raw weights)
def cmd_build(a):
    import torch
    cfg = T.hf_config()
    sd, spec = load_q8(a.q8)
    spec.update(json.loads(a.spec) if a.spec else {})
    spec["prefolded"] = True
    st = T.build_stage(cfg, sd, spec)
    mc, info = C.convert_compile(st, T.IN_SPECS(), ["hidden_out"], a.name, a.out, int8=True)
    quant = info.pop("_quant")
    z = np.load(a.q8)
    # the 7 constexprs in program order must be our q (any order: match by shape and content)
    mine = {k: z[f"{k}_q"] for k in T.LIN}
    match = {}
    for nm, cons, d, s in quant:
        hit = [k for k, q in mine.items() if q.shape == d.shape and np.array_equal(q, d)]
        near = {k: int((q != d).sum()) for k, q in mine.items() if q.shape == d.shape}
        match[nm] = dict(consumer=cons, shape=list(d.shape), identical_to=hit, mismatches=near,
                         scale_rel_diff_vs_q8=({k: float(np.abs(s[:, 0].astype(np.float64) / z[f"{k}_s"] - 1).max()) for k in hit}))
    info["int8_check"] = match
    info["int8_all_identical"] = all(m["identical_to"] for m in match.values()) and len(match) == 7
    mil = (Path(mc) / "model.mil").read_text()
    ops = {}
    for op in __import__("re").findall(r"= ([a-z_0-9]+)\(", mil):
        ops[op] = ops.get(op, 0) + 1
    info["mil_op_census"] = ops
    info["spec"] = {k: (v if not hasattr(v, "tolist") else "vector") for k, v in spec.items()}
    info["q8"] = str(a.q8)
    Path(a.out, f"{a.name}.build.json").write_text(json.dumps(info, indent=1, default=str))
    C.plog(f"A6 build {a.name}: {json.dumps({k: v for k, v in info.items() if k not in ('int8_check', 'mil_op_census')}, default=str)}; "
           f"int8 identical {info['int8_all_identical']}; ops {ops}")


def cmd_ane(a):
    import torch
    torch.set_grad_enabled(False)
    P = prompts()
    cfg = T.hf_config()
    sd, spec = load_q8(a.q8)
    spec.update(json.loads(a.spec) if a.spec else {})
    spec["prefolded"] = True
    R_in, R = float(spec.get("R_in", 1024.0)), float(spec.get("R", 1024.0))
    h_in = [np.load(REF / f"{p['name']}_in.npy") for p in P]
    h_out = [np.load(REF / f"{p['name']}_out.npy").astype(np.float64) for p in P]
    work = C.TMP / f"ane_{a.tag}"
    cases = []
    for p, h in zip(P, h_in):
        ins = T.stage_inputs(h, h.shape[0], R_in)
        for k, v in ins.items():
            C.wbin(work / p["name"] / "in" / f"{k}.bin", v)
        cases.append((work / p["name"] / "in", work / p["name"] / "out"))
    r = C.run_multi(a.model, cases, C.LOGS / f"ane_{a.tag}.log", units=a.units, repeat=10, plan=True, limit=1800)
    res = dict(model=str(a.model), q8=str(a.q8), spec={k: v for k, v in spec.items() if not hasattr(v, "tolist")},
               runner={k: v for k, v in r.items()}, units=a.units)
    if r["status"] != "ok" or "error" in r:
        (L0 / f"ane_{a.tag}.json").write_text(json.dumps(res, indent=1, default=str))
        C.plog(f"A6 ane {a.tag}: runner failed {r.get('status')} {r.get('error')}")
        return
    hat, pad_zero, finite_all, maxs = [], {}, {}, {}
    for p, (ind, outd) in zip(P, cases):
        o = C.rbin(outd / "hidden_out.bin", (C.S, C.D))
        L = len(p["ids"])
        hat.append(o[:L].astype(np.float64) * R)
        pad_zero[p["name"]] = bool(np.all(o[L:] == 0))
        finite_all[p["name"]] = bool(np.isfinite(o).all())
        maxs[p["name"]] = float(np.abs(o).max())
    # the same graph in fp32 with the same int8 weights (the q8 file == compiled int8, checked in build)
    st = T.build_stage(cfg, sd, spec)
    sim_ = []
    for h in h_in:
        L = h.shape[0]
        ins = T.stage_inputs(h, L, R_in)
        ins["hidden"] = C.f16(ins["hidden"])                         # the ANE sees fp16 inputs
        o = st(*[torch.from_numpy(ins[k]) for k in ("hidden", "key_bias", "row_mask")])[0, :L].numpy() * R
        sim_.append(o.astype(np.float64))
    res["G2_ane_vs_fp32_same_int8"] = brief(group_metrics(P, h_in, sim_, hat, R))     # reference output = fp32 sim
    # note for G2: metric with h_out := fp32 sim, so Delta = sim - h_in
    res["G3_ane_vs_hf"] = brief(group_metrics(P, h_in, h_out, hat, R))
    res["sim_fp32_int8_vs_hf"] = brief(group_metrics(P, h_in, h_out, sim_, R))
    res["G4"] = dict(all_finite=all(finite_all.values()), pad_rows_exactly_zero=all(pad_zero.values()),
                     non_finite_prompts=[k for k, v in finite_all.items() if not v],
                     pad_nonzero_prompts=[k for k, v in pad_zero.items() if not v],
                     max_abs_out_scaled=max(maxs.values()), fp16_max=C.FP16_MAX,
                     placement=dict(devices=r.get("devices"), non_ane=r.get("non_ane"), ane_cost_pct=r.get("ane_cost_pct")))
    res["timing"] = dict(first_load_s=r.get("first_load_s"), first_case_predict_ms=r["case_predict_ms"][0] if r["case_predict_ms"] else None,
                         per_case_predict_ms=[c[0] for c in r["case_predict_ms"]], peak_rss_mb=r.get("final_peak_rss_mb"))
    per = {}
    for i, p in enumerate(P):
        m = C.layer_metrics([h_in[i]], [h_out[i]], [hat[i]], R=R)
        per[p["name"]] = dict(e_upd_all=m["e_upd_all"], e_upd_normal=m["e_upd_normal"], cos_min=m["cos_tok_min"])
    res["per_prompt_G3"] = per
    (L0 / f"ane_{a.tag}.json").write_text(json.dumps(res, indent=1, default=str))
    import shutil
    shutil.rmtree(work)
    C.plog(f"A6 ane {a.tag}: G2 {json.dumps(res['G2_ane_vs_fp32_same_int8'])} | G3 {json.dumps(res['G3_ane_vs_hf'])} | "
           f"G4 {json.dumps({k: v for k, v in res['G4'].items() if k != 'placement'})} placement {res['G4']['placement']}")


def cmd_padcheck(a):
    """ANE: real rows must not depend on pad content. p0, cal13, test00 run with zero pads and with garbage pad rows
    (hidden pad rows N(0, 1), the masks unchanged); real-row outputs compared bitwise."""
    work = C.TMP / "padcheck"
    cases, meta = [], []
    g = np.random.default_rng(5)
    for nm in ("p0", "cal13", "test00"):
        h = np.load(REF / f"{nm}_in.npy")
        L = h.shape[0]
        for variant in ("zero_pad", "garbage_pad"):
            ins = T.stage_inputs(h, L, 1024.0)
            if variant == "garbage_pad":
                ins["hidden"][0, L:] = g.standard_normal((C.S - L, C.D))
            for k, v in ins.items():
                C.wbin(work / nm / variant / "in" / f"{k}.bin", v)
            cases.append((work / nm / variant / "in", work / nm / variant / "out"))
            meta.append((nm, variant, L))
    r = C.run_multi(a.model, cases, C.LOGS / "padcheck.log", plan=False)
    res = dict(runner_status=r["status"], cases={})
    outs = {(nm, v): C.rbin(c[1] / "hidden_out.bin", (C.S, C.D)) for (nm, v, L), c in zip(meta, cases)}
    for nm, v, L in meta:
        if v == "garbage_pad":
            a0, a1 = outs[(nm, "zero_pad")], outs[(nm, "garbage_pad")]
            res["cases"][nm] = dict(L=L, real_rows_bitwise_identical=bool(np.array_equal(a0[:L], a1[:L])),
                                    real_rows_max_abs_diff=float(np.abs(a0[:L] - a1[:L]).max()),
                                    garbage_pad_out_rows_max_abs=float(np.abs(a1[L:]).max()),
                                    zero_pad_out_rows_all_zero=bool(np.all(a0[L:] == 0)))
    (L0 / "padcheck.json").write_text(json.dumps(res, indent=1))
    import shutil
    shutil.rmtree(work)
    C.plog(f"A6 padcheck: {json.dumps(res)}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("hold")
    c.add_argument("--ctl-seconds", type=int, default=3600)
    c.add_argument("--fake", action="store_true")
    c = sp.add_parser("build")
    c.add_argument("--q8", required=True)
    c.add_argument("--spec", default="")
    c.add_argument("--name", default="T5Layer00")
    c.add_argument("--out", required=True)
    c = sp.add_parser("ane")
    c.add_argument("--model", required=True)
    c.add_argument("--q8", required=True)
    c.add_argument("--spec", default="")
    c.add_argument("--tag", required=True)
    c.add_argument("--units", default="ane")
    c = sp.add_parser("padcheck")
    c.add_argument("--model", required=True)
    a = ap.parse_args()
    {"hold": cmd_hold, "build": cmd_build, "ane": cmd_ane, "padcheck": cmd_padcheck}[a.cmd](a)


if __name__ == "__main__":
    main()
