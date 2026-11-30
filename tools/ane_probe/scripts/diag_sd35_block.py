#!/usr/bin/env python3
"""Diagnostic: SD3.5M block 0 forward written out explicitly with many intermediate outputs, to
locate where ANE fp16 deviates from Core ML CPU. Same maths as convert_block_sd35.py (qchunk).
Writes inputs/torch outputs to --io-dir and the mlpackage to --out (no int8)."""
import argparse, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_block_sd35 import H, D, DIM, attn_core, _heads, build_block, make_inputs, use_maxnorm_rms  # noqa


class Diag(nn.Module):
    def __init__(self, blk, mode):
        super().__init__()
        self.b, self.mode = blk, mode

    def forward(self, latent_image_embeddings, token_level_text_embeddings, modulation_inputs):
        b = self.b
        x, c, t = latent_image_embeddings, token_level_text_embeddings, modulation_inputs
        nx, g_msa, sh_mlp, sc_mlp, g_mlp, nx2, g_msa2 = b.norm1(x, emb=t)
        nc, cg_msa, csh_mlp, csc_mlp, cg_mlp = b.norm1_context(c, emb=t)
        a = b.attn
        q_raw = _heads(a.to_q(nx), 1)
        k_raw = _heads(a.to_k(nx), 1)
        cq_raw = _heads(a.add_q_proj(nc), 1)
        ck_raw = _heads(a.add_k_proj(nc), 1)
        q, k = a.norm_q(q_raw), a.norm_k(k_raw)
        cq, ck = a.norm_added_q(cq_raw), a.norm_added_k(ck_raw)
        v, cv = _heads(a.to_v(nx), 1), _heads(a.add_v_proj(nc), 1)
        o = attn_core(torch.cat([q, cq], 2), torch.cat([k, ck], 2), torch.cat([v, cv], 2), self.mode)
        o = o.transpose(1, 2).reshape(1, -1, H * D)
        n = x.shape[1]
        attn_img, attn_txt = a.to_out[0](o[:, :n]), a.to_add_out(o[:, n:])
        h = x + g_msa.unsqueeze(1) * attn_img
        a2 = b.attn2
        q2, k2, v2 = a2.norm_q(_heads(a2.to_q(nx2), 1)), a2.norm_k(_heads(a2.to_k(nx2), 1)), _heads(a2.to_v(nx2), 1)
        o2 = attn_core(q2, k2, v2, self.mode).transpose(1, 2).reshape(1, -1, H * D)
        attn2 = a2.to_out[0](o2)
        h = h + g_msa2.unsqueeze(1) * attn2
        m = b.norm2(h) * (1 + sc_mlp[:, None]) + sh_mlp[:, None]
        ff = b.ff(m)
        out_img = h + g_mlp.unsqueeze(1) * ff
        c2 = c + cg_msa.unsqueeze(1) * attn_txt
        mc = b.norm2_context(c2) * (1 + csc_mlp[:, None]) + csh_mlp[:, None]
        ffc = b.ff_context(mc)
        out_txt = c2 + cg_mlp.unsqueeze(1) * ffc
        return (nx, nc, q_raw, k_raw, cq_raw, ck_raw, q, k, cq, ck, o, attn_img, attn_txt, attn2,
                m, ff, mc, ffc, out_img, out_txt)


NAMES = ["nx", "nc", "q_raw", "k_raw", "cq_raw", "ck_raw", "q", "k", "cq", "ck", "attn_o", "attn_img",
         "attn_txt", "attn2", "ff_in", "ff", "ffc_in", "ffc", "out_img", "out_txt"]


def main():
    import coremltools as ct
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--txt", type=int, default=154)
    ap.add_argument("--mode", default="qchunk16")
    ap.add_argument("--rms", default="stock")
    ap.add_argument("--io-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights", type=Path,
                    default=Path(__file__).resolve().parent.parent / "sd35m_probe/weights/block0.safetensors")
    args = ap.parse_args()
    blk = build_block(args.weights)
    if args.rms == "maxnorm":
        use_maxnorm_rms(blk)
    model = Diag(blk, args.mode).eval()
    ex = make_inputs(args.res, args.txt)
    with torch.no_grad():
        ref = model(*ex)
        traced = torch.jit.trace(model, ex, strict=False)
    args.io_dir.mkdir(parents=True, exist_ok=True)
    for name, t in zip(["latent_image_embeddings", "token_level_text_embeddings", "modulation_inputs"], ex):
        t.numpy().astype(np.float32).tofile(args.io_dir / f"in_{name}.bin")
    for name, t in zip(NAMES, ref):
        t.numpy().astype(np.float32).tofile(args.io_dir / f"torch_{name}.bin")
        print(f"torch {name:9s} shape {tuple(t.shape)} absmax {t.abs().max():.4g}")
    ml = ct.convert(traced,
                    inputs=[ct.TensorType(name="latent_image_embeddings", shape=ex[0].shape),
                            ct.TensorType(name="token_level_text_embeddings", shape=ex[1].shape),
                            ct.TensorType(name="modulation_inputs", shape=ex[2].shape)],
                    outputs=[ct.TensorType(name=n) for n in NAMES],
                    minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16,
                    convert_to="mlprogram", skip_model_load=True)
    ml.save(str(args.out))
    print("saved", args.out)


if __name__ == "__main__":
    main()
