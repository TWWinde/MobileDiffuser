#!/usr/bin/env python3
"""Diagnose the block-0 ANE error (results/wan22_mac/block0_check).

Usage (python = sd35m-env/bin/python, children under the watchdog):
  wan22_block0_diag.py torch   (child) per-token reduction magnitudes (sum of squares that an fp16 reduction
                               would see in RMSNorm / LayerNorm), and a torch "fp16 everywhere" emulation
                               (every intermediate rounded to fp16) with per-stage rel error -> diag_torch.json
  wan22_block0_diag.py dbgconvert  (child) Block00 debug stage whose single output concatenates 7 intermediates
                               [norm1-mod, attn1 k after norm_k, attn1 out, hidden after attn1, attn2 out, ffn out,
                               hidden_out] along dim 1 -> block0_check/debug/Block00dbg.mlmodelc
  wan22_block0_diag.py dbgcmp  (child) torch fp32 / int8-emulated refs of the same 7 tensors vs the ANE dump
  wan22_block0_diag.py gates   (child) branch isolation without reconversion: input variants of mod that zero the
                               attn1 gate and/or the FFN gate (mod[k] = -fp16(table[k])) + torch fp32 refs
                               -> block0_check/gates/<variant>/inputs, ref_fp32.bin
  wan22_block0_diag.py gatescmp  ANE dumps vs refs for the variants -> diag_gates.json
  wan22_block0_diag.py ane     error structure of out_ane_full.bin vs ref_fp32.bin (per token / per channel)
                               -> diag_ane.json
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import convert_wan22_split as C  # noqa: E402

D = C.RES / "block0_check"
NAMES = ["hidden", "text", "mod", "rope_cos", "rope_sin"]


def load_inputs():
    shp = dict(hidden=(1, C.N, C.DIM), text=(1, C.TXT, C.DIM), mod=(1, 6, C.DIM), rope_cos=(C.N, 128), rope_sin=(C.N, 128))
    return {k: torch.from_numpy(np.fromfile(D / "inputs" / f"{k}.bin", dtype=np.float32).reshape(s)) for k, s in shp.items()}


def h(x):   # round to fp16 storage
    return x.half().float()


@torch.no_grad()
def forward(m, x, r=lambda t: t, stats=None):
    """WanBlockANE maths; r() applied after every op (identity = fp32; h = fp16 storage emulation)."""
    from wan_probe import rot_half
    S = stats if stats is not None else {}
    hidden, text, mod, cos, sin = (r(x[k]) for k in NAMES)
    e = r(m.scale_shift_table + mod)
    shift, scale, gate, c_shift, c_scale, c_gate = (e[:, i:i + 1] for i in range(6))

    def ln(t, tag):
        mu = r(t.mean(-1, keepdim=True))
        d = r(t - mu)
        ss = r(d * d)
        S[tag + ".sumsq_max_token"] = float(ss.sum(-1).max())
        var = r(ss.mean(-1, keepdim=True))
        return r(d * r(torch.rsqrt(r(var + m.eps))))

    def rms(t, w, tag):
        ss = r(t * t)
        S[tag + ".sumsq_max_token"] = float(ss.sum(-1).max())
        return r(r(t * r(torch.rsqrt(r(ss.mean(-1, keepdim=True) + m.eps)))) * w)

    def attn(a, xx, ctx, tag, rope, nch):
        q, k, v = r(a.to_q(xx)), r(a.to_k(ctx)), r(a.to_v(ctx))
        q, k = rms(q, a.norm_q.weight, tag + ".norm_q"), rms(k, a.norm_k.weight, tag + ".norm_k")
        q, k, v = a.heads_first(q), a.heads_first(k), a.heads_first(v)
        if rope:
            q, k = r(rot_half(q, cos, sin)), r(rot_half(k, cos, sin))
        q = r(q * q.shape[-1] ** -0.5)
        kt = k.transpose(-1, -2)
        size = math.ceil(q.shape[2] / nch)
        o = torch.cat([r(torch.matmul(r(torch.softmax(r(torch.matmul(qc, kt)), -1)), v)) for qc in q.split(size, 2)], 2)
        return r(a.to_out[0](o.transpose(1, 2).flatten(2, 3)))

    out = {}
    n = r(r(ln(hidden, "norm1") * r(1 + scale)) + shift)
    a1 = attn(m.attn1, n, n, "attn1", True, m.q_chunks)
    out["attn1"] = a1
    hidden = r(hidden + r(a1 * gate))
    n2 = r(r(ln(hidden, "norm2") * m.norm2.weight) + m.norm2.bias)
    a2 = attn(m.attn2, n2, text, "attn2", False, m.x_chunks)
    out["attn2"] = a2
    hidden = r(hidden + a2)
    n = r(r(ln(hidden, "norm3") * r(1 + c_scale)) + c_shift)
    f = m.ffn
    w1, b1, w2, b2 = f.net[0].proj.weight, f.net[0].proj.bias, f.net[2].weight, f.net[2].bias
    y = None
    for i in range(0, w1.shape[0], f.piece):
        sl = slice(i, i + f.piece)
        t = r(F.linear(r(F.gelu(r(F.linear(n, w1[sl], b1[sl])), approximate="tanh")), w2[:, sl], b2 if i == 0 else None))
        y = t if y is None else r(y + t)
    out["ffn"] = y
    out["hidden_out"] = r(hidden + r(y * c_gate))
    return out, S


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


@torch.no_grad()
def cmd_torch(a):
    torch.set_grad_enabled(False)
    x = load_inputs()
    sd, _, _ = C.fetch_block(0)
    m = C.build_block(sd)
    del sd
    ref, S = forward(m, x)
    r0 = torch.from_numpy(np.fromfile(D / "ref_fp32.bin", dtype=np.float32)).reshape(ref["hidden_out"].shape)
    res = dict(identity_vs_saved_ref=rel(ref["hidden_out"], r0), reductions_fp32=S)
    # fp16 storage emulation (weights stay fp32 -> isolates activation rounding)
    e16, S16 = forward(m, x, r=h)
    res["fp16_emulation_rel"] = {k: rel(e16[k], ref[k]) for k in ref}
    # fp16 emulation + fp16-rounded weights
    for p in m.parameters():
        p.copy_(h(p))
    e16w, _ = forward(m, x, r=h)
    res["fp16_emulation_fp16_weights_rel"] = {k: rel(e16w[k], ref[k]) for k in ref}
    # per-branch contribution of error to the output (fp32 branch maxima / rms)
    res["branch_rms"] = {k: float(v.pow(2).mean().sqrt()) for k, v in ref.items()}
    (D / "diag_torch.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


def cmd_ane(a):
    y = np.fromfile(D / "out_ane_full.bin", dtype=np.float32).reshape(C.N, C.DIM).astype(np.float64)
    r = np.fromfile(D / "ref_fp32.bin", dtype=np.float32).reshape(C.N, C.DIM).astype(np.float64)
    x = np.fromfile(D / "inputs" / "hidden.bin", dtype=np.float32).reshape(C.N, C.DIM).astype(np.float64)
    e = y - r
    tok = np.linalg.norm(e, axis=1) / np.linalg.norm(r, axis=1)
    ch_err = np.linalg.norm(e, axis=0)
    ch_ref = np.linalg.norm(r, axis=0)
    tot = np.linalg.norm(e)
    top_ch = np.argsort(-ch_err)[:10]
    res = dict(rel_total=float(tot / np.linalg.norm(r)),
               token_rel_pct=dict(zip(["p50", "p90", "p99", "max"], map(float, np.percentile(tok, [50, 90, 99, 100])))),
               worst_tokens=[(int(i), float(tok[i])) for i in np.argsort(-tok)[:10]],
               err_share_top10_channels=float((ch_err[top_ch] ** 2).sum() / tot ** 2),
               top_channels=[(int(c), float(ch_err[c] / tot), float(ch_ref[c] / np.linalg.norm(r))) for c in top_ch],
               err_share_top1pct_tokens=float(np.sort(np.linalg.norm(e, axis=1) ** 2)[-C.N // 100:].sum() / tot ** 2),
               rel_excluding_top10_channels=float(np.linalg.norm(np.delete(e, top_ch, 1)) / np.linalg.norm(np.delete(r, top_ch, 1))),
               ref_maxabs_by_top_channel=[float(np.abs(r[:, c]).max()) for c in top_ch],
               residual_delta_rel=float(np.linalg.norm(e) / np.linalg.norm(r - x)))
    # error per frame (T=21) and spatial row
    tokens = tok.reshape(21, 15, 26)
    res["token_rel_mean_by_frame"] = [round(float(v), 5) for v in tokens.mean((1, 2))]
    (D / "diag_ane.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


DBG = ["norm1_mod", "attn1_k_normed", "attn1_out", "hidden_after_attn1", "attn2_out", "ffn_out", "hidden_out"]


class Dbg(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, hidden, text, mod, rope_cos, rope_sin):
        from wan_probe import chunked_attention, rot_half
        m = self.m
        e = m.scale_shift_table + mod
        shift, scale, gate, c_shift, c_scale, c_gate = (e[:, i:i + 1] for i in range(6))
        n = F.layer_norm(hidden, (m.dim,), eps=m.eps) * (1 + scale) + shift
        a = m.attn1
        q = a.heads_first(a.norm_q(a.to_q(n)))
        kn = a.norm_k(a.to_k(n))
        k = a.heads_first(kn)
        v = a.heads_first(a.to_v(n))
        q, k = rot_half(q, rope_cos, rope_sin), rot_half(k, rope_cos, rope_sin)
        a1 = a.to_out[0](chunked_attention(q, k, v, m.q_chunks).transpose(1, 2).flatten(2, 3))
        h1 = hidden + a1 * gate
        a2 = m.attn2(m.norm2(h1), ctx=text, n_chunks=m.x_chunks)
        h2 = h1 + a2
        n3 = F.layer_norm(h2, (m.dim,), eps=m.eps) * (1 + c_scale) + c_shift
        f = m.ffn(n3)
        return torch.cat([n, kn, a1, h1, a2, f, h2 + f * c_gate], dim=1)


def cmd_dbgconvert(a):
    import subprocess, shutil
    import coremltools as ct
    import coremltools.optimize.coreml as cto
    torch.set_grad_enabled(False)
    d = D / "debug"
    d.mkdir(parents=True, exist_ok=True)
    sd, _, _ = C.fetch_block(0)
    net = Dbg(C.build_block(sd)).eval()
    del sd
    x = load_inputs()
    ex = tuple(x[k] for k in NAMES)
    tr = torch.jit.trace(net, ex, strict=False)
    del net
    ml = ct.convert(tr, inputs=[ct.TensorType(name=k, shape=t.shape) for k, t in zip(NAMES, ex)],
                    outputs=[ct.TensorType(name="dbg_out")], minimum_deployment_target=ct.target.iOS18,
                    compute_precision=ct.precision.FLOAT16, convert_to="mlprogram", skip_model_load=True)
    del tr
    ml = cto.linear_quantize_weights(ml, config=cto.OptimizationConfig(
        op_type_configs={"linear": cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8")}))
    pkg = d / "Block00dbg.mlpackage"
    ml.save(str(pkg))
    del ml
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(d)], check=True, stdout=subprocess.DEVNULL)
    shutil.rmtree(pkg)
    print("dbg compiled", flush=True)


@torch.no_grad()
def cmd_dbgcmp(a):
    import copy
    from wan_probe import fake_int8
    torch.set_grad_enabled(False)
    x = load_inputs()
    sd, _, _ = C.fetch_block(0)
    m = C.build_block(sd)
    del sd
    net = Dbg(m).eval()
    ref = net(*(x[k] for k in NAMES))[0].reshape(7, C.N, C.DIM)
    mq = copy.deepcopy(m)
    fake_int8(mq)
    refq = Dbg(mq)(*(x[k] for k in NAMES))[0].reshape(7, C.N, C.DIM)
    y = torch.from_numpy(np.fromfile(D / "debug" / "dbg_out.bin", dtype=np.float32)).reshape(7, C.N, C.DIM)
    res = {}
    for i, k in enumerate(DBG):
        res[k] = dict(rel_vs_fp32=rel(y[i], ref[i]), rel_vs_int8w=rel(y[i], refq[i]), rel_int8w_vs_fp32=rel(refq[i], ref[i]),
                      ane_maxabs=float(y[i].abs().max()), ref_maxabs=float(ref[i].abs().max()),
                      nonfinite=int((~torch.isfinite(y[i])).sum()))
        print(k, json.dumps(res[k]), flush=True)
    (D / "diag_dbg.json").write_text(json.dumps(res, indent=1))


GATES = {"attn1_off": [2], "ffn_off": [5], "attn1_ffn_off": [2, 5],
         "xattn_only_randtext": [2, 5], "xattn_only_padnoise": [2, 5]}   # text variants: see cmd_gates


@torch.no_grad()
def cmd_gates(a):
    torch.set_grad_enabled(False)
    x = load_inputs()
    sd, _, _ = C.fetch_block(0)
    m = C.build_block(sd)
    del sd
    tab = m.scale_shift_table.detach()
    for name, ks in GATES.items():
        d = D / "gates" / name
        (d / "inputs").mkdir(parents=True, exist_ok=True)
        mod = x["mod"].clone()
        for k in ks:
            mod[:, k] = -h(tab[:, k])
        xx = dict(x, mod=mod)
        g = torch.Generator().manual_seed(7)
        if name == "xattn_only_randtext":     # probe-style random text (randn * 0.1)
            xx["text"] = torch.randn(1, C.TXT, C.DIM, generator=g) * 0.1
        elif name == "xattn_only_padnoise":   # real text, the 483 identical padded rows perturbed
            t = x["text"].clone()
            t[:, 29:] += torch.randn(1, C.TXT - 29, C.DIM, generator=g) * 0.03
            xx["text"] = t
        if (d / "ref_fp32.bin").exists():
            continue
        for k in NAMES:
            xx[k].float().contiguous().numpy().tofile(d / "inputs" / f"{k}.bin")
        m(*(xx[k] for k in NAMES)).numpy().astype(np.float32).tofile(d / "ref_fp32.bin")
        print("gates", name, flush=True)


def cmd_gatescmp(a):
    res = {}
    for name in GATES:
        d = D / "gates" / name
        y = np.fromfile(d / "out_ane.bin", dtype=np.float32).astype(np.float64)
        r = np.fromfile(d / "ref_fp32.bin", dtype=np.float32).astype(np.float64)
        x = np.fromfile(D / "inputs" / "hidden.bin", dtype=np.float32).astype(np.float64)
        e = y - r
        res[name] = dict(rel=float(np.linalg.norm(e) / np.linalg.norm(r)),
                         rel_of_block_delta=float(np.linalg.norm(e) / np.linalg.norm(r - x)),
                         err_norm=float(np.linalg.norm(e)), nonfinite=int((~np.isfinite(y)).sum()))
        print(name, json.dumps(res[name]))
    y = np.fromfile(D / "out_ane_full.bin", dtype=np.float32).astype(np.float64)
    r = np.fromfile(D / "ref_fp32.bin", dtype=np.float32).astype(np.float64)
    x = np.fromfile(D / "inputs" / "hidden.bin", dtype=np.float32).astype(np.float64)
    res["full"] = dict(rel=float(np.linalg.norm(y - r) / np.linalg.norm(r)), rel_of_block_delta=float(np.linalg.norm(y - r) / np.linalg.norm(r - x)),
                       err_norm=float(np.linalg.norm(y - r)))
    print("full", json.dumps(res["full"]))
    (D / "diag_gates.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("torch")
    sp.add_parser("ane")
    sp.add_parser("dbgconvert")
    sp.add_parser("dbgcmp")
    sp.add_parser("gates")
    sp.add_parser("gatescmp")
    a = ap.parse_args()
    {"torch": cmd_torch, "ane": cmd_ane, "dbgconvert": cmd_dbgconvert, "dbgcmp": cmd_dbgcmp, "gates": cmd_gates, "gatescmp": cmd_gatescmp}[a.cmd](a)


if __name__ == "__main__":
    main()
