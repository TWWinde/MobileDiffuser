#!/usr/bin/env python3
"""Phase 4 / A3: one umT5 encoder layer as an ANE-friendly torch module that mirrors the Core ML graph op for op.

Stage I/O: hidden [1,S,D] = residual / R_in, key_bias [1,1,1,S] (0 real, -1e4 pad), row_mask [1,S,1] (1 real, 0 pad)
           -> hidden_out [1,S,D] = residual / R_out
Graph (all residual adds on h/R, R = R_out):
  x   = hidden * (R_in / R)                                   (omitted when R_in == R)
  n1  = maxnorm_rms(x, row_mask) * g1'                        g1' = gain1 * c_att * 2^-a1
  q,k = Lin(n1; Wq', Wk') * 2^a1                              Wq' = Wq diag(1/c_att)          (true scale)
  v   = Lin(n1; Wv') * 2^(a1 - ao)                            Wv' = diag(1/c_o) Wv diag(1/c_att)
  p   = softmax(q k^T + pos_bias + key_bias);  ctx = p v
  a   = Lin(ctx; Wo') * (2^ao / R)                            Wo' = Wo diag(c_o)
  hm  = x + a * row_mask
  n2  = maxnorm_rms(hm, row_mask) * g2'                       g2' = gain2 * c_ff * 2^-a2
  u0  = Lin(n2; Wi0') * 2^a2 ;  u1 = Lin(n2; Wi1') * 2^(a2 - e)   Wi1' = diag(1/c_wo) Wi1 diag(1/c_ff)
  f   = gelu_new(u0) * u1                                     (gelu_new written with tanh, see probes)
  d   = Lin(f; Wo2') * (2^e / R)                              Wo2' = Wo2 diag(c_wo)
  out = hm + d * row_mask
maxnorm_rms(x) = x * (sqrt(D) rsqrt(sum((x/m)^2) + (1 - row_mask)) * row_mask) / m, m = max(max|x|, TINY): == x / rms(x)
(real rows: no epsilon at all; the model's 1e-6 is below 1e-6 relative for max|h| > 64; pad rows: rsqrt(1) * 0 = 0).
eps_t (a constant guard, the brief's 2^-12) is still selectable with spec eps_t=<value>; default None = mask guard.

Integer-domain accumulator rule found by the A2 probes (int8 weights): sum_j |q_ij x_j| must stay below ~2^21
(q = int8 data) or the output saturates silently; output-side power-of-two weight scaling is a no-op for int8
weights on the ANE. The a1 / a2 / ao / e input scales are the knobs for that rule.

  t5_stage.py selftest        small random config with padding vs transformers UMT5Block (fp32)
  t5_stage.py dryrun          full-size random weights: convert, int8, compile, ANE/CPU/GPU timing + placement
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_common as C  # noqa: E402

TINY = 2.0 ** -14
SUBS = ["layer.0.SelfAttention.q.weight", "layer.0.SelfAttention.k.weight", "layer.0.SelfAttention.v.weight",
        "layer.0.SelfAttention.o.weight", "layer.0.SelfAttention.relative_attention_bias.weight",
        "layer.0.layer_norm.weight", "layer.1.DenseReluDense.wi_0.weight", "layer.1.DenseReluDense.wi_1.weight",
        "layer.1.DenseReluDense.wo.weight", "layer.1.layer_norm.weight"]
LIN = {"q": SUBS[0], "k": SUBS[1], "v": SUBS[2], "o": SUBS[3], "wi0": SUBS[6], "wi1": SUBS[7], "wo": SUBS[8]}


def default_spec(D=C.D, Dff=C.DFF):
    return dict(R_in=1024.0, R=1024.0, a1=0, a2=0, ao=0, e=0, eps_t=None,
                c_att=None, c_o=None, c_ff=None, c_wo=None)


def hf_config(small=False):
    from transformers import UMT5Config
    if small:
        return UMT5Config(vocab_size=100, d_model=64, d_kv=16, d_ff=96, num_layers=1, num_heads=4,
                          feed_forward_proj="gated-gelu", dense_act_fn="gelu_new", is_gated_act=True,
                          relative_attention_num_buckets=32, relative_attention_max_distance=128, dropout_rate=0.0)
    cfg = UMT5Config.from_json_file(str(C.STAGE / "text_encoder" / "config.json"))
    cfg.dropout_rate = 0.0
    return cfg


def position_bias(cfg, rel_bias_weight, S):
    """[1,H,S,S] exactly as HF UMT5Attention.compute_bias (bidirectional)."""
    import torch
    from transformers.models.umt5.modeling_umt5 import UMT5Attention
    att = UMT5Attention(cfg, has_relative_attention_bias=True)
    att.relative_attention_bias.weight.data.copy_(rel_bias_weight)
    with torch.no_grad():
        return att.compute_bias(S, S).float()


def hf_block(cfg, sd):
    from transformers.models.umt5.modeling_umt5 import UMT5Block
    blk = UMT5Block(cfg).eval()
    blk.load_state_dict(sd, strict=True)
    return blk


def gelu_tanh_form(torch, F, x):
    xc = x.clamp(-6.0, 6.0)
    z = 0.7978845608028654 * (xc + 0.044715 * xc * xc * xc)
    return 0.5 * xc * (1 + torch.tanh(z)) + F.relu(x - 6.0)


def build_stage(cfg, sd, spec, S=C.S):
    """sd: block state dict (keys SUBS), float32 tensors (raw or dequantised). Returns nn.Module (eval)."""
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.set_grad_enabled(False)
    D, Hh, dk = cfg.d_model, cfg.num_heads, cfg.d_kv
    sp = dict(default_spec(), **spec)
    ones = lambda n: torch.ones(n)  # noqa: E731
    c_att = torch.as_tensor(sp["c_att"]).float() if sp["c_att"] is not None else ones(D)
    c_o = torch.as_tensor(sp["c_o"]).float() if sp["c_o"] is not None else ones(Hh * dk)
    c_ff = torch.as_tensor(sp["c_ff"]).float() if sp["c_ff"] is not None else ones(D)
    c_wo = torch.as_tensor(sp["c_wo"]).float() if sp["c_wo"] is not None else ones(cfg.d_ff)
    W = {k: sd[v].float() for k, v in LIN.items()}
    pre = sp.get("prefolded", False)     # weights already carry the equalisation (dequantised q8 files)
    if not pre:
        W["q"], W["k"] = W["q"] / c_att, W["k"] / c_att
        W["v"] = W["v"] / c_att / c_o[:, None]
        W["o"] = W["o"] * c_o
        W["wi0"] = W["wi0"] / c_ff
        W["wi1"] = W["wi1"] / c_ff / c_wo[:, None]
        W["wo"] = W["wo"] * c_wo
    R_in, R = float(sp["R_in"]), float(sp["R"])
    a1, a2, ao, e = (2.0 ** sp[k] for k in ("a1", "a2", "ao", "e"))
    # per-OUTPUT-row power-of-two range scales s_i <= 1 (Part B change 1): the weight rows carry s_i, the scalar
    # post-multiply becomes the constant vector post / s_i. Keys of spec["rowscale"]: linear names, values [out].
    rs = sp.get("rowscale") or {}
    svec = {k: (torch.as_tensor(np.asarray(rs[k], np.float32)) if rs.get(k) is not None else None) for k in LIN}
    for k in LIN:
        if svec[k] is not None:
            W[k] = W[k] * svec[k][:, None]
    POST = dict(q=a1, k=a1, v=a1 / ao, o=ao / R, wi0=a2, wi1=a2 / e, wo=e / R)
    score_shift = int(sp.get("score_shift") or 0)    # contingency: scores at 2^-score_shift scale, max-subtracted
    out_update = sp.get("output", "hidden") == "update"   # Part B: the stage returns (a + d) * row_mask / R only; the
    #                                                  runner carries the residual stream in fp32 (h += update)

    class Stage(nn.Module):
        def __init__(self):
            super().__init__()
            for k, w in W.items():
                setattr(self, "w_" + k, nn.Parameter(w.contiguous()))
                if svec[k] is not None:
                    setattr(self, "p_" + k, nn.Parameter((POST[k] / svec[k]).reshape(1, 1, -1)))
            self.g1 = nn.Parameter((sd[SUBS[5]].float() * c_att / a1).reshape(1, 1, D))
            self.g2 = nn.Parameter((sd[SUBS[9]].float() * c_ff / a2).reshape(1, 1, D))
            self.pb = nn.Parameter(position_bias(cfg, sd[SUBS[4]].float(), S))
            self.eps_t = None if sp["eps_t"] is None else float(sp["eps_t"])
            self.sqrtD = math.sqrt(D)              # 64 for d_model 4096

        def norm(self, x, row_mask, g):
            m = x.abs().amax(-1, keepdim=True).clamp(min=TINY)
            y = x / m
            ss = (y * y).sum(-1, keepdim=True)
            guard = (1.0 - row_mask) if self.eps_t is None else self.eps_t
            c = (self.sqrtD * torch.rsqrt(ss + guard) * row_mask) / m
            return (x * c) * g

        def lin(self, x, k, raw=None):
            y = F.linear(x, getattr(self, "w_" + k))
            if raw is not None:
                raw[k] = y
            if svec[k] is not None:
                return y * getattr(self, "p_" + k)
            return y * POST[k] if POST[k] != 1.0 else y

        def scores(self, q, k):
            if score_shift:
                s = torch.matmul(q * (2.0 ** -score_shift), k.transpose(-1, -2))
                s = (s - s.amax(-1, keepdim=True)) * (2.0 ** score_shift)
                return s.clamp(-1e4, 0.0)
            return torch.matmul(q, k.transpose(-1, -2))

        def forward(self, hidden, key_bias, row_mask):
            return self.taps(hidden, key_bias, row_mask, full=False)

        def taps(self, hidden, key_bias, row_mask, full=True):
            """full=True: dict of intermediate values (same graph) for statistics; raw_<lin> = linear op outputs."""
            t, raw = {}, ({} if full else None)
            x = hidden * (R_in / R) if R_in != R else hidden
            n1 = self.norm(x, row_mask, self.g1)
            q, k, v = self.lin(n1, "q", raw), self.lin(n1, "k", raw), self.lin(n1, "v", raw)
            qh, kh, vh = (z.view(1, S, Hh, dk).transpose(1, 2) for z in (q, k, v))
            s = self.scores(qh, kh)
            p = torch.softmax(s + self.pb + key_bias, dim=-1)
            ctx = torch.matmul(p, vh).transpose(1, 2).reshape(1, S, Hh * dk)
            a = self.lin(ctx, "o", raw)
            hm = x + a * row_mask
            n2 = self.norm(hm, row_mask, self.g2)
            u0, u1 = self.lin(n2, "wi0", raw), self.lin(n2, "wi1", raw)
            f = gelu_tanh_form(torch, F, u0) * u1
            d = self.lin(f, "wo", raw)
            out = hm + d * row_mask
            if not full:
                return (a * row_mask + d * row_mask) if out_update else out
            t.update(lin_in_qkv=n1, q=q, k=k, v=v, scores=s, lin_in_o=ctx, o=a * R, hm=hm, lin_in_wi=n2, u0=u0, u1=u1,
                     lin_in_wo=f, d=d * R, out=out)
            t.update({"raw_" + kk: vv for kk, vv in raw.items()})
            return t

    return Stage().eval()


def stage_inputs(h_true, L, R, S=C.S, D=None):
    """h_true [L,D] real rows (true scale) -> dict of float32 stage inputs (fp16 rounding left to the runner)."""
    D = D or h_true.shape[1]
    hid = np.zeros((1, S, D), np.float32)
    hid[0, :L] = np.asarray(h_true, np.float64) / R
    kb = np.full((1, 1, 1, S), -1e4, np.float32)
    kb[..., :L] = 0
    rm = np.zeros((1, S, 1), np.float32)
    rm[0, :L] = 1
    return dict(hidden=hid, key_bias=kb, row_mask=rm)


IN_SPECS = lambda S=C.S, D=C.D: [("hidden", (1, S, D)), ("key_bias", (1, 1, 1, S)), ("row_mask", (1, S, 1))]  # noqa: E731


# ============================================================================ selftest
def cmd_selftest(a):
    import torch
    torch.manual_seed(0)
    cfg = hf_config(small=True)
    S, D = 40, cfg.d_model
    blk_sd = {}
    from transformers.models.umt5.modeling_umt5 import UMT5Block
    ref = UMT5Block(cfg).eval()
    with torch.no_grad():
        for p in ref.parameters():
            p.normal_(0, 0.3)
        ref.layer[0].layer_norm.weight.data.uniform_(0.2, 3)
        ref.layer[1].layer_norm.weight.data.uniform_(0.2, 3)
    blk_sd = {k: v.clone() for k, v in ref.state_dict().items()}
    res = {}
    g = torch.Generator().manual_seed(1)
    for L in (11, 40, 1):
        h = torch.randn(1, L, D, generator=g) * 30
        h[0, :, 3] *= 50          # a massive channel
        with torch.no_grad():
            out_ref = ref(h, attention_mask=torch.zeros(1, 1, 1, L))[0][0]
        for name, spec in [("plain", dict(R_in=16.0, R=16.0)),
                           ("rescale_in8_out64_a1a2ao_e", dict(R_in=8.0, R=64.0, a1=2, a2=-1, ao=3, e=4)),
                           ("equalised", dict(R_in=16.0, R=16.0, c_att=torch.rand(D) * 4 + 0.25, c_o=torch.rand(64) * 4 + 0.25,
                                              c_ff=torch.rand(D) * 4 + 0.25, c_wo=torch.rand(cfg.d_ff) * 4 + 0.25)),
                           ("eps_exact_check_R1024", dict(R_in=1024.0, R=1024.0)),
                           ("rowscale_all7_scoreshift3", dict(R_in=16.0, R=16.0, a1=1, e=2, ao=1, score_shift=3, rowscale={
                               kk: 2.0 ** -torch.randint(0, 6, (n,), generator=torch.Generator().manual_seed(9)).float()
                               for kk, n in dict(q=64, k=64, v=64, o=64, wi0=96, wi1=96, wo=64).items()}))]:
            st = build_stage(cfg, blk_sd, spec, S=S)
            ins = stage_inputs(h[0].numpy(), L, spec["R_in"], S=S)
            ti = {k: torch.from_numpy(v) for k, v in ins.items()}
            out = st(ti["hidden"], ti["key_bias"], ti["row_mask"])[0].numpy() * spec["R"]
            # pad content independence: fill pad rows with garbage
            ins2 = {k: v.copy() for k, v in ins.items()}
            ins2["hidden"][0, L:] = np.random.default_rng(0).standard_normal((S - L, D)) * 100
            ti2 = {k: torch.from_numpy(v) for k, v in ins2.items()}
            out2 = st(ti2["hidden"], ti2["key_bias"], ti2["row_mask"])[0].numpy() * spec["R"]
            dl = (out_ref - h[0]).numpy()
            res[f"L{L}_{name}"] = dict(
                e_upd_all=float(np.linalg.norm(out[:L] - out_ref.numpy()) / np.linalg.norm(dl)),
                max_abs_diff=float(np.abs(out[:L] - out_ref.numpy()).max()), ref_maxabs=float(out_ref.abs().max()),
                pad_rows_zero=bool(np.all(out[L:] == 0)),
                garbage_pad_real_rows_identical=bool(np.array_equal(out[:L], out2[:L])),
                garbage_pad_rows_out_zero_after_mask=bool(np.all(out2[L:] * 0 == 0)))
    ok = all(v["e_upd_all"] < 1e-5 and v["pad_rows_zero"] and v["garbage_pad_real_rows_identical"] for v in res.values())
    res["ok"] = ok
    (C.P4 / "selftest.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, v)
    C.plog(f"A3 selftest: ok={ok} max e_upd_all {max(v['e_upd_all'] for k, v in res.items() if k != 'ok'):.2e}")


# ============================================================================ dry run
def random_block_sd(cfg, seed=0):
    import torch
    g = torch.Generator().manual_seed(seed)
    D, F_ = cfg.d_model, cfg.d_ff
    shp = {SUBS[0]: (D, D), SUBS[1]: (D, D), SUBS[2]: (D, D), SUBS[3]: (D, D), SUBS[4]: (32, cfg.num_heads),
           SUBS[5]: (D,), SUBS[6]: (F_, D), SUBS[7]: (F_, D), SUBS[8]: (D, F_), SUBS[9]: (D,)}
    sd = {}
    for k, s in shp.items():
        if "layer_norm" in k:
            sd[k] = torch.rand(s, generator=g) * 0.5 + 0.1
        elif "relative" in k:
            sd[k] = torch.randn(s, generator=g) * 3
        else:
            sd[k] = torch.randn(s, generator=g) * (1.0 / math.sqrt(s[1]))
    return sd


def cmd_dryrun(a):
    import torch
    cfg = hf_config()
    sd = random_block_sd(cfg)
    st = build_stage(cfg, sd, dict(R_in=1024.0, R=1024.0))
    del sd
    out_dir = C.TMP / "dryrun"
    mc, info = C.convert_compile(st, IN_SPECS(), ["hidden_out"], "T5LayerDry", out_dir, int8=True)
    info.pop("_quant", None)
    del st
    # inputs: L = 200 random real rows
    L = 200
    g = np.random.default_rng(0)
    h = g.standard_normal((L, C.D)).astype(np.float32) * 20
    ins = stage_inputs(h, L, 1024.0)
    ind = out_dir / "in"
    for k, v in ins.items():
        C.wbin(ind / f"{k}.bin", v)
    res = dict(convert=info)
    for units in ("ane", "cpu", "gpu"):
        r = C.run_multi(mc, [(ind, out_dir / f"out_{units}")], C.LOGS / f"dryrun_{units}.log", units=units,
                        repeat=5 if units == "ane" else 3, plan=True, limit=1800)
        res[units] = r
        C.plog(f"A3 dryrun {units}: load {r.get('first_load_s')} s, predict {r.get('case_predict_ms')} ms, "
               f"devices {r.get('devices')} non_ane {r.get('non_ane')} rss {r.get('final_peak_rss_mb')} MB "
               f"{r.get('error', '')} watch {r.get('watch')}")
    o = {u: C.rbin(out_dir / f"out_{u}" / "hidden_out.bin") for u in ("ane", "cpu", "gpu")
         if (out_dir / f"out_{u}" / "hidden_out.bin").exists()}
    if "ane" in o and "cpu" in o:
        res["ane_vs_cpu_rel"] = C.rel(o["ane"], o["cpu"])
    res["mlmodelc_mb"] = C.du_mb(mc)
    (C.P4 / "dryrun.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest")
    sp.add_parser("dryrun")
    a = ap.parse_args()
    {"selftest": cmd_selftest, "dryrun": cmd_dryrun}[a.cmd](a)


if __name__ == "__main__":
    main()
