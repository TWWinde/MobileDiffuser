#!/usr/bin/env python3
"""Phase 4 / A2: ANE micro-probes with tiny synthetic models (no network). Each probe = one compiled model run
through `wan_probe_run --multi`; references in float64 from the fp16-rounded inputs. Results -> phase4/probes/.

  t5_probes.py run --probe lin|elem|gelu|rms|attn|all   convert + compile + run + evaluate (+ delete the model)

lin   (int8 weights) overflow of linear outputs / partial sums beyond 2^15; precision of int8 linear with the
      weights x1, x64 (output /64), x2^-6 (output x64)
elem  fp16 activation overflow (x*k beyond 65504, then *1/8), subnormals ((x*2^-k)*2^k with runtime scales),
      exp overflow
gelu  gelu_new candidates on x in [-300, 300]: exp form of the brief, native tanh / sigmoid forms, native gelu
rms   the brief's max-normalised RMS norm vs the Qwen3 form, rows incl. massive / zero / masked rows
attn  q k^T (act x act matmul) + const position bias + key_bias(-1e4), softmax, attn v; score magnitudes to ~600
"""
import argparse, json, shutil, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_common as C  # noqa: E402

PD = C.P4 / "probes"
WD = C.TMP / "probes"


def torch_nn():
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.set_grad_enabled(False)
    return torch, nn, F


def run_model(name, module, ins, outs, inputs, int8=False):
    """inputs: dict name -> array (float32; fp16-rounded by the runner). Returns (outputs dict, runner dict, info)."""
    mc, info = C.convert_compile(module, ins, outs, name, WD, int8=int8)
    ind, outd = WD / f"{name}_in", WD / f"{name}_out"
    for k, v in inputs.items():
        C.wbin(ind / f"{k}.bin", v)
    r = C.run_multi(mc, [(ind, outd)], C.LOGS / f"probe_{name}.log", repeat=3)
    o = {k: C.rbin(outd / f"{k}.bin").reshape([s for n, s in OUTSHAPES[name] if n == k][0]) for k in outs} \
        if r["status"] == "ok" and "error" not in r else {}
    info["mlmodelc_mb"] = C.du_mb(mc)
    if "_quant" in info:
        QUANT[name] = info.pop("_quant")
        info["quantized_ops"] = [(q[0], q[1], list(q[2].shape)) for q in QUANT[name]]
    shutil.rmtree(mc)
    shutil.rmtree(ind)
    shutil.rmtree(outd)
    return o, r, info


OUTSHAPES = {}
QUANT = {}


def errstats(y, ref, mask=None):
    y, ref = np.asarray(y, np.float64), np.asarray(ref, np.float64)
    if mask is not None:
        y, ref = y[mask], ref[mask]
    d = np.abs(y - ref)
    fin = np.isfinite(y)
    return dict(max_abs=float(d[fin].max()) if fin.any() else None, mean_abs=float(d[fin].mean()) if fin.any() else None,
                rel_l2=C.rel(np.where(fin, y, 0), ref), nonfinite=int((~fin).sum()), n=int(y.size))


# ============================================================================ lin
def probe_lin():
    torch, nn, F = torch_nn()
    Cc = 4096
    # overflow rows: 0 ones, 1 +1|-1 halves, 2 alternating +-1, 3 ones*0.5, 4 e0, 5 -1|+1 halves, 6 ones/16, 7 ones*16
    Wo = np.zeros((8, Cc), np.float32)
    Wo[0] = 1
    Wo[1, :Cc // 2], Wo[1, Cc // 2:] = 1, -1
    Wo[2] = np.where(np.arange(Cc) % 2 == 0, 1, -1)
    Wo[3] = 0.5
    Wo[4, 0] = 1
    Wo[5, :Cc // 2], Wo[5, Cc // 2:] = -1, 1
    Wo[6] = 1 / 16
    Wo[7] = 16
    g = np.random.default_rng(3)
    Wr = (g.standard_normal((512, Cc)) * 0.02).astype(np.float32)

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.wo = nn.Parameter(torch.from_numpy(Wo))
            self.w1 = nn.Parameter(torch.from_numpy(Wr))
            self.w64 = nn.Parameter(torch.from_numpy(Wr * 64))
            self.wm = nn.Parameter(torch.from_numpy(Wr / 64))

        def forward(self, xo, xp, kin):
            return (F.linear(xo, self.wo), F.linear(xp, self.w1), F.linear(xp, self.w64) * (1 / 64), F.linear(xp, self.wm) * 64.0,
                    F.linear(xo, self.wo) * kin)

    # xo tokens 0..31: constant c with 4096 c = 1e3 .. 2e5 ; tokens 32..63: +c | -c halves with 2048 c = 1e3 .. 2e5
    xo = np.zeros((1, 64, Cc), np.float32)
    tg = np.logspace(3, np.log10(2e5), 32)
    for t in range(32):
        xo[0, t] = tg[t] / Cc
        xo[0, 32 + t, :Cc // 2] = tg[t] / (Cc // 2)
        xo[0, 32 + t, Cc // 2:] = -tg[t] / (Cc // 2)
    xo = C.f16(xo)
    SC = [1, 0.1, 0.01, 0.001]
    xp = g.standard_normal((1, 256, Cc)).astype(np.float32)
    for r in range(256):
        xp[0, r] *= SC[r % 4]
    xp = C.f16(xp)
    ins = [("xo", (1, 64, Cc)), ("xp", (1, 256, Cc)), ("kin", (1, 1, 8))]
    outs = ["ov", "p1", "p64", "pm64", "ovs"]
    OUTSHAPES["lin"] = [("ov", (64, 8)), ("p1", (256, 512)), ("p64", (256, 512)), ("pm64", (256, 512)), ("ovs", (64, 8))]
    kin = np.full((1, 1, 8), 1 / 64, np.float32)
    o, r, info = run_model("lin", M().eval(), ins, outs, dict(xo=xo, xp=xp, kin=kin), int8=True)
    res = dict(runner=r, info=info)
    if not o:
        return res
    # int8 weights as the converter quantises them (per-row symmetric)
    def q8(w):
        s = np.abs(w).max(1, keepdims=True) / 127
        s16 = C.f16(s)
        return np.clip(np.round(C.f16(w) / s16), -127, 127) * s16
    ref_ov = xo[0].astype(np.float64) @ Wo.T.astype(np.float64)
    tab = []
    for t in range(64):
        tab.append(dict(token=t, pattern="const" if t < 32 else "+c|-c", true_sum_row0=float(ref_ov[t, 0]),
                        partial_sum_bound=float(np.abs(xo[0, t]).sum()),
                        out=[float(v) for v in o["ov"][t]], ref=[float(v) for v in ref_ov[t]]))
    res["overflow_table"] = tab
    # overflowed linear followed by x(1/64) from a runtime input: inf propagates or a saturated value?
    bad = ~np.isfinite(o["ov"])
    res["overflow_then_scale"] = dict(n_overflowed=int(bad.sum()), downstream_values=sorted({float(v) for v in o["ovs"][bad]})[:8],
                                      downstream_all_inf=bool(np.all(np.isinf(o["ovs"][bad]))),
                                      finite_part_rel=C.rel(o["ovs"][~bad], o["ov"][~bad] / 64))
    # summary: first token (const pattern) where row 0 deviates by more than 1% or is non-finite
    def first_bad(rows, col):
        for t in rows:
            y, rf = o["ov"][t, col], ref_ov[t, col]
            if not np.isfinite(y) or abs(y - rf) > 0.01 * max(abs(rf), 1.0) + 0.05:
                return dict(token=t, out=float(y), ref=float(rf), bound=float(np.abs(xo[0, t]).sum()) * abs(Wo[col]).max())
        return None
    res["first_bad"] = {f"row{c}_{p}": first_bad(range(0, 32) if p == "const" else range(32, 64), c)
                        for c in range(8) for p in ("const", "halves")}
    ref_p = {}
    # exact dequantised weights of the model (int8 data * fp16 scale, as extracted after quantisation)
    deq = [q[2].astype(np.float64) * q[3].astype(np.float64) for q in QUANT["lin"]]
    assert [d.shape for d in deq] == [(8, Cc), (512, Cc), (512, Cc), (512, Cc)], [d.shape for d in deq]
    res["int8_data_identical_x1_x64"] = bool(np.array_equal(QUANT["lin"][1][2], QUANT["lin"][2][2]))
    res["int8_data_identical_x1_xm64"] = bool(np.array_equal(QUANT["lin"][1][2], QUANT["lin"][3][2]))
    res["replica_q8_mismatch_frac"] = float((np.round(C.f16(Wr) / C.f16(np.abs(Wr).max(1, keepdims=True) / 127))
                                             != QUANT["lin"][1][2]).mean())
    Wq = deq[1]
    # integer-domain partial-sum bound per token for row 0 (data 127 everywhere): sum |q x|
    res["row0_int_partial_bound"] = [float((np.abs(QUANT["lin"][0][2][0].astype(np.float64)) * np.abs(xo[0, t])).sum())
                                     for t in range(64)]
    for k, mult, di in (("p1", 1, 1), ("p64", 64, 2), ("pm64", 1 / 64, 3)):
        ref = xp[0].astype(np.float64) @ (deq[di] / mult).T
        ref_p[k] = {str(s): errstats(o[k][i::4], ref[i::4]) for i, s in enumerate(SC)}
        ref_p[k]["vs_q8_of_unscaled"] = {str(s): C.rel(o[k][i::4], (xp[0].astype(np.float64) @ Wq.T)[i::4])
                                         for i, s in enumerate(SC)}
    res["precision_int8"] = ref_p
    return res


# ============================================================================ elem
def probe_elem():
    torch, nn, F = torch_nn()
    Cc = 4096

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(64, 64) * 0.1)

        def forward(self, x, ku, kd, sd, su):
            a = x * ku                    # overflow candidates
            b = a * kd                    # back down (kd = 1/8)
            c = (x * sd) * su             # subnormal round trip (sd * su = 1)
            e = torch.exp(x * 0.001)      # exp overflow for x > ~11090
            l = F.linear(x[:, :, :64], self.w)
            return a, b, c, e, l

    # rows 0..63: x = values 1e3 .. 6e4 (overflow test); rows 64..255: powers of two 2^-14 .. 2^0 (subnormal test)
    x = np.zeros((1, 256, Cc), np.float32)
    big = np.linspace(1e3, 6e4, 64 * Cc).reshape(64, Cc)
    x[0, :64] = big
    pw = 2.0 ** np.linspace(-14, 0, 192 * Cc).reshape(192, Cc)
    x[0, 64:] = pw * np.where(np.arange(Cc) % 2 == 0, 1, -1)
    x = C.f16(x)
    ku = np.full((1, 1, Cc), 4.0, np.float32)
    kd = np.full((1, 1, Cc), 0.125, np.float32)
    ks = np.array([2, 4, 6, 8, 10, 12, 14, 16])          # channel block b (512 wide) uses 2^-ks[b] then 2^ks[b]
    sd = np.repeat(2.0 ** -ks, Cc // 8)[None, None].astype(np.float32)
    su = np.repeat(2.0 ** ks, Cc // 8)[None, None].astype(np.float32)
    ins = [("x", (1, 256, Cc)), ("ku", (1, 1, Cc)), ("kd", (1, 1, Cc)), ("sd", (1, 1, Cc)), ("su", (1, 1, Cc))]
    outs = ["a", "b", "c", "e", "l"]
    OUTSHAPES["elem"] = [("a", (256, Cc)), ("b", (256, Cc)), ("c", (256, Cc)), ("e", (256, Cc)), ("l", (256, 64))]
    o, r, info = run_model("elem", M().eval(), ins, outs, dict(x=x, ku=ku, kd=kd, sd=sd, su=su))
    res = dict(runner=r, info=info)
    if not o:
        return res
    xb = x[0, :64].astype(np.float64)
    a, b = o["a"][:64], o["b"][:64]
    over = xb * 4 > 65504
    res["overflow_mul"] = dict(
        n_over=int(over.sum()), a_over_values=sorted({str(v) for v in np.unique(a[over])[:5]}),
        a_over_all_inf=bool(np.all(np.isinf(a[over]))), a_over_all_65504=bool(np.all(a[over] == 65504)),
        b_over_unique=[float(v) for v in np.unique(b[over])[:6]], b_over_expected_if_exact=[float(xb[over].min() / 2), float(xb[over].max() / 2)],
        b_over_rel_to_exact=errstats(b[over], xb[over] * 0.5), a_under_err=errstats(a[~over], xb[~over] * 4))
    ex = np.exp(xb * 0.001)
    eo = o["e"][:64]
    res["exp"] = dict(n_over=int((ex > 65504).sum()), out_over_unique=[float(v) for v in np.unique(eo[ex > 65504])[:4]],
                      under_rel=errstats(eo[ex <= 65504], ex[ex <= 65504]))
    xs = x[0, 64:].astype(np.float64)
    cs = o["c"][64:]
    sub = {}
    for bi, k in enumerate(ks):
        cols = slice(bi * 512, (bi + 1) * 512)
        xv, cv = xs[:, cols], cs[:, cols]
        inter = np.abs(xv) * 2.0 ** -k           # magnitude of the intermediate
        bins = {}
        for lo in range(-30, 1, 2):
            m = (inter >= 2.0 ** lo) & (inter < 2.0 ** (lo + 2))
            if m.any():
                rr = np.abs(cv[m] - xv[m]) / np.abs(xv[m])
                bins[f"2^{lo}..2^{lo + 2}"] = dict(n=int(m.sum()), zero_frac=float((cv[m] == 0).mean()),
                                                   rel_err_median=float(np.median(rr)), rel_err_max=float(rr.max()))
        sub[f"k={k}"] = bins
    res["subnormal_roundtrip"] = sub
    return res


# ============================================================================ gelu
def gelu_new64(x):
    x = np.asarray(x, np.float64)
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def probe_gelu():
    torch, nn, F = torch_nn()
    Cc = 4096

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(64, 64) * 0.1)

        def forward(self, x):
            xc = x.clamp(-6.0, 6.0)
            z = (0.7978845608 * (xc + 0.044715 * xc * xc * xc)).clamp(-5.5, 5.5)
            g_exp = xc / (1 + torch.exp(-2 * z)) + F.relu(x - 6.0)
            g_tanh = 0.5 * xc * (1 + torch.tanh(z)) + F.relu(x - 6.0)
            g_sig = xc * torch.sigmoid(2 * z) + F.relu(x - 6.0)
            g_nat = F.gelu(x, approximate="tanh")
            # unclamped z variant (tanh saturates by itself)
            z2 = 0.7978845608 * (xc + 0.044715 * xc * xc * xc)
            g_tanh2 = 0.5 * xc * (1 + torch.tanh(z2)) + F.relu(x - 6.0)
            l = F.linear(x[:, :, :64], self.w)
            return g_exp, g_tanh, g_sig, g_nat, g_tanh2, l

    Rs = [0.01, 0.1, 0.5, 1, 2, 3, 4, 6, 8, 16, 32, 64, 100, 200, 300, 300]
    x = np.zeros((1, 256, Cc), np.float32)
    for r in range(256):
        R = Rs[r % 16]
        x[0, r] = np.linspace(-R, R, Cc) + (r // 16) * (R / Cc / 16)
    x = C.f16(x)
    names = ["g_exp", "g_tanh", "g_sig", "g_nat", "g_tanh2", "l"]
    OUTSHAPES["gelu"] = [(n, (256, Cc)) for n in names[:-1]] + [("l", (256, 64))]
    o, r, info = run_model("gelu", M().eval(), [("x", (1, 256, Cc))], names, dict(x=x))
    res = dict(runner=r, info=info)
    if not o:
        return res
    ref = gelu_new64(x[0])
    for n in names[:-1]:
        d = {}
        for i, R in enumerate(Rs[:15]):
            rows = np.arange(i, 256, 16) if R != 300 else np.concatenate([np.arange(14, 256, 16), np.arange(15, 256, 16)])
            d[f"|x|<={R}"] = errstats(o[n][rows], ref[rows])
        ae = np.abs(o[n] - ref)
        d["overall_max_abs"] = float(np.nanmax(ae))
        d["argmax_x"] = float(x[0].ravel()[np.nanargmax(ae)])
        d["nonfinite"] = int((~np.isfinite(o[n])).sum())
        # error relative to |gelu| where |x| >= 0.5
        m = np.abs(x[0]) >= 0.5
        d["max_rel_|x|>=0.5"] = float((ae[m] / np.abs(ref[m])).max())
        res[n] = d
    return res


# ============================================================================ rms
def probe_rms():
    torch, nn, F = torch_nn()
    Cc = 4096
    g = np.random.default_rng(7)
    gain = (np.abs(g.standard_normal(Cc)) * 0.3 + 0.05).astype(np.float32)
    gain[[5, 77, 1000]] = [4.0, 12.0, 0.01]
    TINY = 2.0 ** -14

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.g = nn.Parameter(torch.from_numpy(gain))

        def forward(self, x, row_mask):
            m = x.abs().amax(-1, keepdim=True).clamp(min=TINY)
            y = x / m
            ss = (y * y).sum(-1, keepdim=True)
            c = (64.0 * torch.rsqrt(ss + 2.0 ** -12) * row_mask) / m
            n = (x * c) * self.g
            # Qwen3-style alternative
            n2 = y * torch.rsqrt((y * y).mean(-1, keepdim=True) + 1e-6) * self.g * row_mask
            # plain (overflows for large rows)
            n3 = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * self.g * row_mask
            return n, n2, n3

    x = np.zeros((1, 256, Cc), np.float32)
    kinds = []
    scales = [1e-3, 1e-2, 0.1, 1, 10, 100, 1000, 4000]
    for r in range(256):
        k = r % 16
        if k < 8:
            x[0, r] = g.standard_normal(Cc) * scales[k]
            kinds.append(f"gauss{scales[k]:g}")
        elif k < 13:  # massive: one element 1e3..1e4 x the others
            ratio = [1e3, 3e3, 1e4, 1e4, 3e3][k - 8]
            base = [0.01, 0.1, 1.0, 5.0, 0.001][k - 8]
            x[0, r] = g.standard_normal(Cc) * base
            x[0, r, (r * 37) % Cc] = base * ratio * (1 if r % 2 else -1)
            kinds.append(f"massive_base{base:g}_ratio{ratio:g}")
        elif k == 13:
            kinds.append("zero")
        elif k == 14:
            x[0, r] = g.standard_normal(Cc) * 3.0
            kinds.append("masked_nonzero")
        else:
            x[0, r] = g.standard_normal(Cc) * 2.0 ** -12
            kinds.append("gauss2^-12")
    x = C.f16(x)
    mask = np.ones((1, 256, 1), np.float32)
    mask[0, [r for r in range(256) if kinds[r] == "masked_nonzero"]] = 0
    OUTSHAPES["rms"] = [(n, (256, Cc)) for n in ("n", "n2", "n3")]
    o, r, info = run_model("rms", M().eval(), [("x", (1, 256, Cc)), ("row_mask", (1, 256, 1))], ["n", "n2", "n3"],
                           dict(x=x, row_mask=mask))
    res = dict(runner=r, info=info)
    if not o:
        return res
    xd = x[0].astype(np.float64)
    rms = np.sqrt((xd * xd).mean(-1, keepdims=True) + 0.0)
    ref = np.where(rms > 0, xd / np.where(rms > 0, rms, 1), 0) * gain * mask[0]
    for n in ("n", "n2", "n3"):
        d = {}
        for kind in sorted(set(kinds)):
            rows = [i for i, k in enumerate(kinds) if k == kind]
            y = o[n][rows]
            d[kind] = dict(errstats(y, ref[rows]), exact_zero=bool(np.all(y == 0)) if kind in ("zero", "masked_nonzero") else None,
                           nan=int(np.isnan(y).sum()))
        res[n] = d
    res["note"] = "ref = gain * x / rms(x) (eps 0) * mask, float64 from the fp16-rounded x"
    return res


# ============================================================================ attn
def probe_attn():
    torch, nn, F = torch_nn()
    Hh, Ss, Dk = 64, 256, 64
    g = np.random.default_rng(11)
    pb = (g.standard_normal((1, Hh, Ss, Ss)) * 3).astype(np.float32)

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.pb = nn.Parameter(torch.from_numpy(pb))

        def forward(self, q, k, v, key_bias):
            s = torch.matmul(q, k.transpose(-1, -2))
            p = torch.softmax(s + self.pb + key_bias, dim=-1)
            ctx = torch.matmul(p, v)
            return s, p, ctx

    # head h: q,k ~ N(0, sig_h^2); score std = 8 sig_h^2; max |score| from ~10 to ~600
    sig = np.sqrt(np.geomspace(0.3, 25, Hh) / 8)
    q = (g.standard_normal((1, Hh, Ss, Dk)) * sig[None, :, None, None]).astype(np.float32)
    k = (g.standard_normal((1, Hh, Ss, Dk)) * sig[None, :, None, None]).astype(np.float32)
    v = (g.standard_normal((1, Hh, Ss, Dk)) * 2).astype(np.float32)
    q, k, v = C.f16(q), C.f16(k), C.f16(v)
    L = 200
    kb = np.zeros((1, 1, 1, Ss), np.float32)
    kb[..., L:] = -1e4
    OUTSHAPES["attn"] = [("s", (Hh, Ss, Ss)), ("p", (Hh, Ss, Ss)), ("ctx", (Hh, Ss, Dk))]
    o, r, info = run_model("attn", M().eval(), [("q", (1, Hh, Ss, Dk)), ("k", (1, Hh, Ss, Dk)), ("v", (1, Hh, Ss, Dk)),
                                                ("key_bias", (1, 1, 1, Ss))], ["s", "p", "ctx"],
                           dict(q=q, k=k, v=v, key_bias=kb))
    res = dict(runner=r, info=info)
    if not o:
        return res
    qd, kd_, vd = q[0].astype(np.float64), k[0].astype(np.float64), v[0].astype(np.float64)
    s = qd @ kd_.transpose(0, 2, 1)
    pb16 = C.f16(pb)[0].astype(np.float64)

    def softmax(z):
        z = z - z.max(-1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(-1, keepdims=True)
    p = softmax(s + pb16 + kb[0])
    ctx = p @ vd
    # reference from the ANE's own fp16 scores (isolates softmax + attn v from the matmul / score rounding)
    p_own = softmax(o["s"].astype(np.float64) + pb16 + kb[0])
    ctx_own = p_own @ vd
    per = []
    for h in range(0, Hh, 4):
        sm = float(np.abs(s[h]).max())
        per.append(dict(head=h, max_abs_score=sm,
                        score_err=errstats(o["s"][h], s[h]),
                        score_abs_err_over_ulp=float(np.abs(o["s"][h] - s[h]).max() / (2.0 ** (np.floor(np.log2(sm)) - 10))),
                        p_maxabs_err=float(np.abs(o["p"][h] - p[h]).max()),
                        p_pad_max=float(np.abs(o["p"][h][:, L:]).max()),
                        ctx_rel=C.rel(o["ctx"][h], ctx[h]), ctx_rel_vs_own_scores=C.rel(o["ctx"][h], ctx_own[h]),
                        ctx_rel_fp16_scores_vs_exact=C.rel(ctx_own[h], ctx[h])))
    res["per_head"] = per
    return res


PROBES = dict(lin=probe_lin, elem=probe_elem, gelu=probe_gelu, rms=probe_rms, attn=probe_attn)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("run")
    c.add_argument("--probe", required=True)
    a = ap.parse_args()
    PD.mkdir(parents=True, exist_ok=True)
    WD.mkdir(parents=True, exist_ok=True)
    C.LOGS.mkdir(parents=True, exist_ok=True)
    for p in (list(PROBES) if a.probe == "all" else a.probe.split(",")):
        t0 = time.time()
        res = PROBES[p]()
        res["wall_s"] = round(time.time() - t0, 1)
        (PD / f"{p}.json").write_text(json.dumps(res, indent=1, default=float))
        C.plog(f"A2 probe {p}: done in {res['wall_s']}s, runner {res['runner'].get('status')} "
               f"{res['runner'].get('devices')} non_ane {res['runner'].get('non_ane')} {res['runner'].get('error', '')}")


if __name__ == "__main__":
    main()
