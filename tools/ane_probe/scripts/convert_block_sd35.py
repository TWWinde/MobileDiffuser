#!/usr/bin/env python3
"""Convert ONE SD3.5-Medium MMDiT-X JointTransformerBlock (dual attention: joint attn + image-only
attn2, RMS qk-norm, SD35AdaLayerNormZeroX) to Core ML for ANE placement/latency probing.

Real weights are read from a small safetensors file holding only `transformer_blocks.<i>.*`
(see fetch_sd35_block_weights.py); --random uses random init instead.

Attention variants (both attentions use --mode unless --mode2 is given for attn2):
  sdpa     : F.scaled_dot_product_attention (never use at 1024)
  manual   : explicit full score matrix
  qchunkN  : exact attention, queries split into N chunks along the token axis, each chunk
             softmaxed against all keys, results concatenated

Modes of operation:
  --equiv  : PyTorch float32 equivalence check custom processors vs diffusers' stock processors
  default  : trace + ct.convert (FLOAT16, iOS18 mlprogram) [+ --int8] and save --out; with
             --io-dir also dump the trace inputs and the float32 torch outputs as raw .bin
"""
import argparse, gc, json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

H, D, DIM = 24, 64, 1536


def attn_core(q, k, v, mode: str):
    # q,k,v: [B, H, S, D]
    if mode == "sdpa":
        return F.scaled_dot_product_attention(q, k, v)
    scale = q.shape[-1] ** -0.5
    if mode == "manual":
        return torch.matmul(torch.softmax(torch.matmul(q * scale, k.transpose(-1, -2)), dim=-1), v)
    if mode.startswith("qchunk"):
        n = int(mode[len("qchunk"):])
        size = math.ceil(q.shape[2] / n)
        kt = k.transpose(-1, -2)
        return torch.cat([torch.matmul(torch.softmax(torch.matmul(qc * scale, kt), dim=-1), v)
                          for qc in q.split(size, dim=2)], dim=2)
    raise ValueError(mode)


def _heads(x, b):
    return x.view(b, -1, H, x.shape[-1] // H).transpose(1, 2)


class MulRMS(nn.Module):
    """RMSNorm identical in maths to diffusers RMSNorm but squares with x * x instead of
    x.pow(2): on this Mac's ANE the converted ios18.pow(x, 2) is inaccurate (isolated per-head
    RMSNorm relL2 0.46 vs torch with pow, 5e-4 with x*x; see rms_probe_sd35.py)."""

    def __init__(self, src):
        super().__init__()
        self.eps = src.eps
        self.weight = src.weight

    def forward(self, x):
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + self.eps) * self.weight


class MaxNormRMS(MulRMS):
    """fp16-overflow-safe variant, also exact: m = max|x| (clamped >= 1e-2), u = x / m,
    y = u * rsqrt(mean(u*u) + eps / m^2) * w  ==  x * rsqrt(mean(x^2) + eps) * w."""

    def forward(self, x):
        m = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-2)
        u = x / m
        return u * torch.rsqrt((u * u).mean(-1, keepdim=True) + self.eps / (m * m)) * self.weight


def use_custom_rms(blk, kind="mul"):
    cls = {"mul": MulRMS, "maxnorm": MaxNormRMS}[kind]
    for a, names in [(blk.attn, ["norm_q", "norm_k", "norm_added_q", "norm_added_k"]),
                     (blk.attn2, ["norm_q", "norm_k"])]:
        for n in names:
            src = getattr(a, n)
            setattr(a, n, cls(src))


def use_maxnorm_rms(blk):  # kept for diag script
    use_custom_rms(blk, "maxnorm")


class JointProc:
    """Same maths as diffusers JointAttnProcessor2_0 (projections, per-head RMSNorm on q/k for
    image and text streams, concat image|text), with pluggable attention core."""

    def __init__(self, mode):
        self.mode = mode

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, *a, **kw):
        b, n_img = hidden_states.shape[0], hidden_states.shape[1]
        q, k, v = (_heads(attn.to_q(hidden_states), b), _heads(attn.to_k(hidden_states), b),
                   _heads(attn.to_v(hidden_states), b))
        if attn.norm_q is not None:
            q = attn.norm_q(q)
        if attn.norm_k is not None:
            k = attn.norm_k(k)
        cq = _heads(attn.add_q_proj(encoder_hidden_states), b)
        ck = _heads(attn.add_k_proj(encoder_hidden_states), b)
        cv = _heads(attn.add_v_proj(encoder_hidden_states), b)
        if attn.norm_added_q is not None:
            cq = attn.norm_added_q(cq)
        if attn.norm_added_k is not None:
            ck = attn.norm_added_k(ck)
        q, k, v = torch.cat([q, cq], 2), torch.cat([k, ck], 2), torch.cat([v, cv], 2)
        o = attn_core(q, k, v, self.mode).transpose(1, 2).reshape(b, -1, H * D)
        img, txt = o[:, :n_img], o[:, n_img:]
        if not attn.context_pre_only:
            txt = attn.to_add_out(txt)
        return attn.to_out[1](attn.to_out[0](img)), txt


class SelfProc:
    """attn2: image-only self attention with its own RMSNorm on q/k (diffusers JointAttnProcessor2_0
    called without encoder_hidden_states)."""

    def __init__(self, mode):
        self.mode = mode

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, *a, **kw):
        assert encoder_hidden_states is None
        b = hidden_states.shape[0]
        q, k, v = (_heads(attn.to_q(hidden_states), b), _heads(attn.to_k(hidden_states), b),
                   _heads(attn.to_v(hidden_states), b))
        if attn.norm_q is not None:
            q = attn.norm_q(q)
        if attn.norm_k is not None:
            k = attn.norm_k(k)
        o = attn_core(q, k, v, self.mode).transpose(1, 2).reshape(b, -1, H * D)
        return attn.to_out[1](attn.to_out[0](o))


def build_block(weights: Path | None, block_idx: int = 0):
    from diffusers.models.attention import JointTransformerBlock
    blk = JointTransformerBlock(dim=DIM, num_attention_heads=H, attention_head_dim=D,
                                context_pre_only=False, qk_norm="rms_norm", use_dual_attention=True)
    if weights is not None:
        from safetensors.torch import load_file
        pre = f"transformer_blocks.{block_idx}."
        sd = {k[len(pre):]: v.float() for k, v in load_file(str(weights)).items() if k.startswith(pre)}
        res = blk.load_state_dict(sd, strict=False)
        assert not res.missing_keys and not res.unexpected_keys, res
        print(f"[weights] loaded {len(sd)} tensors from {weights.name}, no missing/unexpected keys")
    return blk.float().eval()


class OneBlock(nn.Module):
    def __init__(self, blk):
        super().__init__()
        self.block = blk

    def forward(self, latent_image_embeddings, token_level_text_embeddings, modulation_inputs):
        txt, img = self.block(latent_image_embeddings, token_level_text_embeddings, modulation_inputs)
        return img, txt


def make_inputs(res, txt, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = (res // 16) ** 2
    return (torch.randn(1, n, DIM, generator=g),
            0.1 * torch.randn(1, txt, DIM, generator=g),
            torch.randn(1, DIM, generator=g))


def stats(a, b):
    d = (a - b).abs()
    return dict(maxabs=float(d.max()), relL2=float((a - b).norm() / b.norm()),
                ref_absmax=float(b.abs().max()))


def equiv(args):
    from diffusers.models.attention_processor import JointAttnProcessor2_0
    blk = build_block(None if args.random else args.weights)
    ex = make_inputs(args.res, args.txt, args.seed)
    model = OneBlock(blk).eval()
    with torch.no_grad():
        blk.attn.set_processor(JointAttnProcessor2_0()); blk.attn2.set_processor(JointAttnProcessor2_0())
        ref = model(*ex)
        out = {}
        for m in [args.mode, "sdpa", "manual"]:
            blk.attn.set_processor(JointProc(m)); blk.attn2.set_processor(SelfProc(args.mode2 or m if m == args.mode else m))
            o = model(*ex)
            out[m] = {"img": stats(o[0], ref[0]), "txt": stats(o[1], ref[1])}
        # same custom processors + fp16-safe max-normalised RMSNorm
        blk.attn.set_processor(JointProc(args.mode)); blk.attn2.set_processor(SelfProc(args.mode2 or args.mode))
        saved = {n: getattr(blk.attn, n) for n in ["norm_q", "norm_k", "norm_added_q", "norm_added_k"]}
        saved2 = {n: getattr(blk.attn2, n) for n in ["norm_q", "norm_k"]}
        for kind in ["mul", "maxnorm"]:
            use_custom_rms(blk, kind)
            o = model(*ex)
            out[f"{args.mode}+{kind}_rms"] = {"img": stats(o[0], ref[0]), "txt": stats(o[1], ref[1])}
            for n, v in saved.items():
                setattr(blk.attn, n, v)
            for n, v in saved2.items():
                setattr(blk.attn2, n, v)
    # magnitude of q/k before RMSNorm and of x^2 means (fp16 overflow risk indicators)
    probe = {}
    with torch.no_grad():
        nh, *_ = blk.norm1(ex[0], emb=ex[2])
        nc, *_ = blk.norm1_context(ex[1], emb=ex[2])
        for name, lin, x in [("img_q", blk.attn.to_q, nh), ("img_k", blk.attn.to_k, nh),
                             ("txt_q", blk.attn.add_q_proj, nc), ("txt_k", blk.attn.add_k_proj, nc)]:
            y = _heads(lin(x), 1)
            probe[name] = dict(absmax=float(y.abs().max()), max_meansq=float(y.pow(2).mean(-1).max()))
    print(json.dumps({"res": args.res, "txt": args.txt, "vs_stock_diffusers": out,
                      "ref_out_absmax": {"img": float(ref[0].abs().max()), "txt": float(ref[1].abs().max())},
                      "pre_norm_qk": probe}, indent=1))


def convert(args):
    import coremltools as ct
    blk = build_block(None if args.random else args.weights)
    if args.random:
        torch.manual_seed(0)
    blk.attn.set_processor(JointProc(args.mode))
    blk.attn2.set_processor(SelfProc(args.mode2 or args.mode))
    if args.rms != "stock":
        use_custom_rms(blk, args.rms)
    model = OneBlock(blk).eval()
    ex = make_inputs(args.res, args.txt, args.seed)
    with torch.no_grad():
        ref = model(*ex)
        traced = torch.jit.trace(model, ex, strict=False)
    if args.io_dir:
        args.io_dir.mkdir(parents=True, exist_ok=True)
        for name, t in zip(["latent_image_embeddings", "token_level_text_embeddings", "modulation_inputs"], ex):
            t.numpy().astype(np.float32).tofile(args.io_dir / f"in_{name}.bin")
        for name, t in zip(["latent_image_embeddings_out", "token_level_text_embeddings_out"], ref):
            t.numpy().astype(np.float32).tofile(args.io_dir / f"torch_{name}.bin")
        print(f"[io] wrote inputs + torch fp32 outputs to {args.io_dir}")
    t0 = time.time()
    ml = ct.convert(
        traced,
        inputs=[ct.TensorType(name="latent_image_embeddings", shape=ex[0].shape),
                ct.TensorType(name="token_level_text_embeddings", shape=ex[1].shape),
                ct.TensorType(name="modulation_inputs", shape=ex[2].shape)],
        outputs=[ct.TensorType(name="latent_image_embeddings_out"),
                 ct.TensorType(name="token_level_text_embeddings_out")],
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
        convert_to="mlprogram",
        skip_model_load=True,
    )
    t_conv = time.time() - t0
    if args.int8:
        cfg = ct.optimize.coreml.OptimizationConfig(
            global_config=ct.optimize.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8"))
        ml = ct.optimize.coreml.linear_quantize_weights(ml, config=cfg)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ml.save(str(args.out))
    print(f"[convert] saved {args.out} res={args.res} img_tokens={ex[0].shape[1]} txt={args.txt} "
          f"mode={args.mode} mode2={args.mode2 or args.mode} rms={args.rms} int8={args.int8} random={args.random} "
          f"ct.convert {t_conv:.1f}s total {time.time()-t0:.1f}s")
    del ml, traced; gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, choices=[512, 1024], required=True)
    ap.add_argument("--mode", default="qchunk16")
    ap.add_argument("--mode2", default=None, help="attention mode for attn2 (default: --mode)")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--txt", type=int, default=154, help="text tokens: 154 (CLIP-L+G) or 410 (+256 T5)")
    ap.add_argument("--weights", type=Path,
                    default=Path(__file__).resolve().parent.parent / "sd35m_probe/weights/block0.safetensors")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rms", choices=["stock", "mul", "maxnorm"], default="mul",
                    help="q/k RMSNorm: diffusers stock (x.pow(2), inaccurate on ANE), mul (x*x, default), "
                         "maxnorm (x*x after dividing by max|x|; fp16-overflow-safe). All exact in fp32.")
    ap.add_argument("--equiv", action="store_true")
    ap.add_argument("--io-dir", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.equiv:
        equiv(args)
    else:
        assert args.out, "--out required"
        convert(args)


if __name__ == "__main__":
    main()
