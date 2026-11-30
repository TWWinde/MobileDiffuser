#!/usr/bin/env python3
"""Go / no-go for the FastWan2.2 TI2V-5B block stages: block 0 with real weights and real inputs.

Inputs: hidden = patchify(seeded N(0,1) latent [1,48,21,30,52], seed 42); text = text_embedder(p0 umT5 embeds);
mod = time_proj(t=1000) unflattened [1,6,3072]; rope_cos/sin from the stage folder.

Usage (python = sd35m-env/bin/python):
  wan22_block0.py data   (child) inputs -> results/wan22_mac/block0_check/inputs/*.bin, torch fp32 reference
                         ref_fp32.bin, int8-weight emulation ref_fp32_int8w.bin, activation maxima
                         act_stats.json, real-weight exactness of WanBlockANE vs stock diffusers block (3x8x8 grid)
  wan22_block0.py run    orchestrate: data (30 min watchdog), convert Block00 (20 min), ANE load + 5 timed
                         predictions (25 min), compare -> block0_check/block0_result.json
"""
import argparse, copy, json, math, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import convert_wan22_split as C  # noqa: E402

D = C.RES / "block0_check"
FP16_MAX, ANE_LIN_SAT = 65504.0, 32768.0


def mx(t):
    return float(t.detach().abs().max())


@torch.no_grad()
def instrumented(m, hidden, text, mod, cos, sin):
    """Same maths as WanBlockANE.forward (ffsplit, chunked attention) with max |activation| recorded."""
    from wan_probe import rot_half
    s = {}
    e = m.scale_shift_table + mod
    shift, scale, gate, c_shift, c_scale, c_gate = (e[:, i:i + 1] for i in range(6))
    s["mod_plus_table"] = mx(e)
    s["hidden_in"] = mx(hidden)
    n = F.layer_norm(hidden, (m.dim,), eps=m.eps) * (1 + scale) + shift
    s["norm1_modulated"] = mx(n)

    def attn(a, x, ctx, tag, rope, n_chunks):
        q_lin, k_lin, v = a.to_q(x), a.to_k(ctx), a.to_v(ctx)
        s[f"{tag}.to_q"], s[f"{tag}.to_k"], s[f"{tag}.to_v"] = mx(q_lin), mx(k_lin), mx(v)
        q, k = a.norm_q(q_lin), a.norm_k(k_lin)
        s[f"{tag}.norm_q"], s[f"{tag}.norm_k"] = mx(q), mx(k)
        q, k, v = a.heads_first(q), a.heads_first(k), a.heads_first(v)
        if rope:
            q, k = rot_half(q, cos, sin), rot_half(k, cos, sin)
        qs = q * q.shape[-1] ** -0.5
        kt = k.transpose(-1, -2)
        size = math.ceil(q.shape[2] / n_chunks)
        outs, smax, sabs = [], -1e30, 0.0
        for qc in qs.split(size, dim=2):
            sc = torch.matmul(qc, kt)
            smax, sabs = max(smax, float(sc.max())), max(sabs, mx(sc))
            outs.append(torch.matmul(torch.softmax(sc, -1), v))
        o = torch.cat(outs, 2).transpose(1, 2).flatten(2, 3)
        s[f"{tag}.scores_absmax"], s[f"{tag}.attn_out(pre to_out)"] = sabs, mx(o)
        y = a.to_out[0](o)
        s[f"{tag}.to_out"] = mx(y)
        return y

    a = attn(m.attn1, n, n, "attn1", True, m.q_chunks)
    hidden = hidden + a * gate
    s["attn1*gate"], s["hidden_after_attn1"] = mx(a * gate), mx(hidden)
    n2 = m.norm2(hidden)
    s["norm2"] = mx(n2)
    hidden = hidden + attn(m.attn2, n2, text, "attn2", False, m.x_chunks)
    s["hidden_after_attn2"] = mx(hidden)
    n = F.layer_norm(hidden, (m.dim,), eps=m.eps) * (1 + c_scale) + c_shift
    s["norm3_modulated"] = mx(n)
    f = m.ffn
    w1, b1, w2, b2 = f.net[0].proj.weight, f.net[0].proj.bias, f.net[2].weight, f.net[2].bias
    y, p1, pg, p2, run = None, 0.0, 0.0, 0.0, 0.0
    for i in range(0, w1.shape[0], f.piece):
        sl = slice(i, i + f.piece)
        h1 = F.linear(n, w1[sl], b1[sl])
        g = F.gelu(h1, approximate="tanh")
        t = F.linear(g, w2[:, sl], b2 if i == 0 else None)
        y = t if y is None else y + t
        p1, pg, p2, run = max(p1, mx(h1)), max(pg, mx(g)), max(p2, mx(t)), max(run, mx(y))
    s["ffn.proj (linear 1)"], s["ffn.gelu"], s["ffn.piece linear 2"], s["ffn.partial sum"] = p1, pg, p2, run
    s["ffn_out"], s["ffn*c_gate"] = mx(y), mx(y * c_gate)
    out = hidden + y * c_gate
    s["hidden_out"] = mx(out)
    return out, s


@torch.no_grad()
def cmd_data(a):
    import wan22_parts as P
    from wan_probe import rel, fake_int8, rope_tables_half, stock_rope
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock
    torch.set_grad_enabled(False)
    ind = D / "inputs"
    ind.mkdir(parents=True, exist_ok=True)
    parts = P.WanParts.from_file(str(C.STAGE / "small_parts.safetensors"))
    g = torch.Generator().manual_seed(42)
    lat = torch.randn(1, 48, 21, 30, 52, generator=g)
    emb = torch.from_numpy(np.load(C.RES / "embeds" / "p0.npy"))[None]
    x = dict(hidden=parts.patchify(lat), text=parts.text(emb), mod=parts.time(1000.0)[0],
             rope_cos=torch.from_numpy(np.load(C.STAGE / "rope_cos.npy")),
             rope_sin=torch.from_numpy(np.load(C.STAGE / "rope_sin.npy")))
    del parts
    info = {k: dict(shape=list(v.shape), maxabs=mx(v), rms=float(v.pow(2).mean().sqrt())) for k, v in x.items()}
    for k, v in x.items():
        v.float().contiguous().numpy().tofile(ind / f"{k}.bin")
    print("[data] inputs", json.dumps(info), flush=True)
    sd, nb, dt = C.fetch_block(0)
    info["fetch"] = dict(bytes=nb, s=round(dt, 1))
    info["max_abs_weight"] = {k: mx(v) for k, v in sd.items()}
    # 1) real-weight exactness of the ANE formulation vs the stock diffusers block on a small grid
    stock = WanTransformerBlock(C.DIM, C.FFN_DIM, C.HEADS, qk_norm="rms_norm_across_heads", cross_attn_norm=True,
                                eps=1e-6).eval()
    stock.load_state_dict(sd, strict=True)
    m = C.build_block(sd)
    del sd
    T, Hh, Ww = 3, 8, 8
    gs = torch.Generator().manual_seed(1)
    hs = torch.randn(1, T * Hh * Ww, C.DIM, generator=gs) * x["hidden"].std()
    fr = stock_rope(T, Hh, Ww)
    cs, sn = rope_tables_half(fr)
    qc, xc = m.q_chunks, m.x_chunks
    m.q_chunks, m.x_chunks = 5, 2
    r_small = rel(m(hs, x["text"], x["mod"], cs, sn), stock(hs, x["text"], x["mod"], fr))
    m.q_chunks, m.x_chunks = qc, xc
    info["ane_formulation_vs_stock_rel_3x8x8"] = r_small
    print(f"[data] WanBlockANE vs stock diffusers block (real weights, 3x8x8): rel {r_small:.3e}", flush=True)
    del stock
    # 2) fp32 reference at N=8190 + activation maxima
    t0 = time.time()
    names = ["hidden", "text", "mod", "rope_cos", "rope_sin"]
    ref = m(*(x[k] for k in names))
    info["ref_s"] = round(time.time() - t0, 1)
    ref.numpy().astype(np.float32).tofile(D / "ref_fp32.bin")
    out_i, stats = instrumented(m, *(x[k] for k in names))
    info["instrumented_vs_ref_rel"] = rel(out_i, ref)
    del out_i
    info["ref_out"] = dict(maxabs=mx(ref), rms=float(ref.pow(2).mean().sqrt()), finite=bool(torch.isfinite(ref).all()),
                           rel_change_vs_input=rel(ref, x["hidden"]))
    mq = copy.deepcopy(m)
    fake_int8(mq)
    rq = mq(*(x[k] for k in names))
    rq.numpy().astype(np.float32).tofile(D / "ref_fp32_int8w.bin")
    info["rel_int8w_vs_fp32_torch"] = rel(rq, ref)
    # fp16-weight + fp16-input emulation is not attempted in torch-CPU (fp16 matmul unsupported/slow on CPU)
    (D / "act_stats.json").write_text(json.dumps(dict(fp16_max=FP16_MAX, ane_linear_saturation=ANE_LIN_SAT, stats=stats), indent=1))
    (D / "data_info.json").write_text(json.dumps(info, indent=1))
    print("[data] act stats", json.dumps(stats), flush=True)
    print("[data] done", json.dumps({k: v for k, v in info.items() if k != "max_abs_weight"}), flush=True)


def cmd_run(a):
    from wan_probe import watched, free_gb, du_mb
    D.mkdir(parents=True, exist_ok=True)
    log = D / "log.txt"
    res = dict(t_start=time.strftime("%F %T"), disk_free_gb=free_gb())
    if not (D / "ref_fp32.bin").exists():
        st, wall, pk = watched([C.PY, "-u", HERE / "wan22_block0.py", "data"], log, 30 * 60)
        res["data"] = dict(status=st, wall_s=round(wall, 1), **pk)
        C.plog(f"block0 data: {st} {wall:.0f}s {pk}")
        if st != "ok":
            (D / "block0_result.json").write_text(json.dumps(res, indent=1))
            sys.exit(1)
    if not C.loads_ok(0):
        st, wall, pk = C.convert_watched(0, log)
        res["convert"] = dict(status=st, wall_s=round(wall, 1), **pk)
        C.plog(f"block0 convert: {st} {wall:.0f}s {pk}")
        if st != "ok":
            (D / "block0_result.json").write_text(json.dumps(res, indent=1))
            sys.exit(1)
    res["convert_info"] = json.loads((C.STAGE / "Block00.convert.json").read_text())
    res["mlmodelc_mb"] = du_mb(C.STAGE / "Block00.mlmodelc")
    out_bin = D / "out_ane.bin"
    st, wall, pk, txt = C.run_runner(C.STAGE / "Block00.mlmodelc", log, inputs=D / "inputs", out=out_bin, predict=5)
    res["ane"] = dict(status=st, wall_s=round(wall, 1), **pk, **C.parse_runner(txt))
    if out_bin.exists():
        y = np.fromfile(out_bin, dtype=np.float32)
        r = np.fromfile(D / "ref_fp32.bin", dtype=np.float32)
        rq = np.fromfile(D / "ref_fp32_int8w.bin", dtype=np.float32)
        ok = np.isfinite(y)
        res["out_nonfinite"] = int((~ok).sum())
        res["rel_ane_vs_fp32"] = float(np.linalg.norm((y[ok] - r[ok]).astype(np.float64)) / np.linalg.norm(r.astype(np.float64)))
        res["rel_ane_vs_fp32_int8w"] = float(np.linalg.norm((y[ok] - rq[ok]).astype(np.float64)) / np.linalg.norm(rq.astype(np.float64)))
        res["out_maxabs"], res["ref_maxabs"] = float(np.abs(y[ok]).max()), float(np.abs(r).max())
        res["maxabs_err"] = float(np.abs(y[ok] - r[ok]).max())
        np.save(D / "out_ane_first16k.npy", y[:16384])
        out_bin.unlink()
    (D / "block0_result.json").write_text(json.dumps(res, indent=1))
    C.plog("block0 result: " + json.dumps({k: v for k, v in res.items() if k not in ("convert_info",)}))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("data")
    sp.add_parser("run")
    a = ap.parse_args()
    {"data": cmd_data, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
