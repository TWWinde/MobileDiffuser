#!/usr/bin/env python3
"""Isolated per-head RMSNorm variants as tiny Core ML models, to find an ANE-accurate form.
Input x: real q_raw dump from diag (shape 1x24xSx64), weight = block0 attn.norm_q.weight.
Variants: stock (diffusers RMSNorm), maxnorm, scaled16 (x/16), sqrtdiv (x / sqrt(mean+eps)),
 l2 (x * rsqrt(sum x^2 + D*eps) * sqrt(D)), flat (reshape to [1, 24*S, 64] first)."""
import argparse, math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file


class R(nn.Module):
    def __init__(self, w, kind, eps=1e-6):
        super().__init__()
        self.w, self.kind, self.eps = nn.Parameter(w), kind, eps

    def forward(self, x):
        k, e = self.kind, self.eps
        if k == "stock":
            v = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
            return x * torch.rsqrt(v + e) * self.w
        if k == "maxnorm":
            m = x.abs().amax(-1, keepdim=True).clamp(min=1e-2); u = x / m
            return u * torch.rsqrt(u.pow(2).mean(-1, keepdim=True) + e / (m * m)) * self.w
        if k == "scaled16":
            u = x * (1 / 16)
            return u * torch.rsqrt(u.pow(2).mean(-1, keepdim=True) + e / 256) * self.w
        if k == "sqrtdiv":
            return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + e) * self.w
        if k == "l2":
            return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + x.shape[-1] * e) * (math.sqrt(x.shape[-1])) * self.w
        if k == "mulself":
            return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + e) * self.w
        if k == "flat":
            s = x.shape
            y = x.reshape(1, s[1] * s[2], s[3])
            y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + e)
            return y.reshape(s) * self.w
        if k == "identity_mean":  # output only the mean of squares (diagnostic)
            return x.pow(2).mean(-1, keepdim=True)
        if k == "identity_rsqrt":
            return torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + e)
        raise ValueError(k)


def main():
    import coremltools as ct
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=Path, required=True)
    ap.add_argument("--shape", default="1,24,1024,64")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--kinds", default="stock,maxnorm,scaled16,sqrtdiv,l2,mulself,flat,identity_mean,identity_rsqrt")
    ap.add_argument("--outdir", type=Path, required=True)
    a = ap.parse_args()
    shape = [int(s) for s in a.shape.split(",")]
    x = torch.from_numpy(np.fromfile(a.x, np.float32).reshape(shape))
    w = load_file(str(a.weights))["transformer_blocks.0.attn.norm_q.weight"].float()
    for kind in a.kinds.split(","):
        d = a.outdir / kind; d.mkdir(parents=True, exist_ok=True)
        m = R(w.clone(), kind).eval()
        with torch.no_grad():
            ref = m(x); tr = torch.jit.trace(m, (x,))
        x.numpy().tofile(d / "in_x.bin"); ref.numpy().astype(np.float32).tofile(d / "torch_y.bin")
        ml = ct.convert(tr, inputs=[ct.TensorType(name="x", shape=x.shape)], outputs=[ct.TensorType(name="y")],
                        minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16,
                        convert_to="mlprogram", skip_model_load=True)
        ml.save(str(d / f"rms_{kind}.mlpackage"))
        print("saved", kind)


if __name__ == "__main__":
    main()
