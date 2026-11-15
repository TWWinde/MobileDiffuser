#!/usr/bin/env python3
"""Cost of the non-attention part of a FLUX.2 Klein single-stream block on the ANE, and exact rewrites of it.

The block is re-implemented here (random weights, int8, half-split RoPE, exact 16-chunk attention) so the
linear part can be restructured. Stock structure:
  n   = (1 + scale) * LayerNorm(x) + shift
  h   = W1 n                       3072 -> 27648  (q, k, v: 3 x 3072; SwiGLU input: 2 x 9216)
  o   = attention(q, k, v)
  m   = silu(a) * b                9216
  out = x + gate * W2 [o, m]       12288 -> 3072

Mode = flags joined by "_":
  noattn   attention replaced by v
  s1       W1 as five separate linears (q, k, v, a, b) instead of one linear + split
  s2       W2 as two linears (attention part, MLP part) + add instead of concat + one linear
  conv     linears as 1x1 convolutions in (1, C, 1, S) layout
  convhw   linears as 1x1 convolutions in (1, C, G+4, G) layout (text rows first)
  tc{n}    linears applied to n token chunks separately
  f        like s1 + s2 but every piece 3072 wide (9 linears in, 4 linears out)
  nomlp    MLP branch removed (cost of the MLP half)
  noln     LayerNorm + modulation removed

Usage: linear_probe.py OUT_DIR --res 1024 --txt 256 --modes base,s1,s2,...
"""
import argparse, math, re, subprocess, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DIM, HEADS, HD, MLP = 3072, 24, 128, 9216


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w


def rot(x, cos, sin):
    return x * cos[None, :, None, :] + torch.cat([-x[..., HD // 2:], x[..., :HD // 2]], dim=-1) * sin[None, :, None, :]


def attention(q, k, v, n=16):
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    kt = k.transpose(-1, -2)
    size = math.ceil(q.shape[2] / n)
    o = torch.cat([torch.matmul(torch.softmax(torch.matmul(qc * HD ** -0.5, kt), dim=-1), v)
                   for qc in q.split(size, dim=2)], dim=2)
    return o.transpose(1, 2).flatten(2, 3)


class Block(nn.Module):
    def __init__(self, mode, grid, n_txt):
        super().__init__()
        self.f = set(mode.split("_"))
        self.grid, self.n_txt = grid, n_txt
        self.tc = next((int(x[2:]) for x in self.f if re.fullmatch(r"tc\d+", x)), 1)
        g = torch.Generator().manual_seed(0)
        self.w1 = nn.Parameter(torch.randn(3 * DIM + 2 * MLP, DIM, generator=g) * DIM ** -0.5)
        self.w2 = nn.Parameter(torch.randn(DIM, DIM + MLP, generator=g) * (DIM + MLP) ** -0.5)
        self.nq, self.nk = nn.Parameter(torch.ones(HD)), nn.Parameter(torch.ones(HD))

    def lin(self, x, w):
        """x [1,S,Cin] -> [1,S,Cout] with weight w [Cout,Cin]"""
        if "conv" in self.f or "convhw" in self.f:
            s = x.shape[1]
            xc = x.transpose(1, 2)
            xc = xc.reshape(1, -1, s // self.grid, self.grid) if "convhw" in self.f else xc.unsqueeze(2)
            y = F.conv2d(xc, w[:, :, None, None])
            return y.reshape(1, w.shape[0], s).transpose(1, 2)
        if self.tc > 1:
            return torch.cat([F.linear(c, w) for c in x.split(math.ceil(x.shape[1] / self.tc), dim=1)], dim=1)
        return F.linear(x, w)

    def forward(self, x, mod, cos, sin):
        shift, scale, gate = mod.chunk(3, dim=-1)
        n = x if "noln" in self.f else (1 + scale) * F.layer_norm(x, (DIM,), eps=1e-6) + shift
        sizes = [DIM, DIM, DIM, MLP, MLP]
        fw = next((int(x[1:]) for x in self.f if re.fullmatch(r"f\d+", x)), 0)
        if fw:                 # q, k, v as 3072-wide linears; MLP in pieces of width fw
            q, k, v = (self.lin(n, w) for w in self.w1[:3 * DIM].split(DIM, dim=0))
            u = lambda t: t.unflatten(-1, (HEADS, HD))  # noqa: E731
            o = v if "noattn" in self.f else attention(rot(rms(u(q), self.nq), cos, sin),
                                                       rot(rms(u(k), self.nk), cos, sin), u(v))
            y = self.lin(o, self.w2[:, :DIM])
            wa, wb = self.w1[3 * DIM:3 * DIM + MLP].split(fw, dim=0), self.w1[3 * DIM + MLP:].split(fw, dim=0)
            for i, (a_, b_) in enumerate(zip(wa, wb)):
                y = y + self.lin(F.silu(self.lin(n, a_)) * self.lin(n, b_), self.w2[:, DIM + i * fw:DIM + (i + 1) * fw])
            return x + gate * y
        if "f" in self.f:      # everything in 3072-wide pieces: 9 linears in, 4 linears out, no wide tensor at all
            p = [self.lin(n, w) for w in self.w1.split(DIM, dim=0)]
            q, k, v = p[:3]
            u = lambda t: t.unflatten(-1, (HEADS, HD))  # noqa: E731
            o = v if "noattn" in self.f else attention(rot(rms(u(q), self.nq), cos, sin),
                                                       rot(rms(u(k), self.nk), cos, sin), u(v))
            y = self.lin(o, self.w2[:, :DIM])
            for i in range(3):
                y = y + self.lin(F.silu(p[3 + i]) * p[6 + i], self.w2[:, DIM * (1 + i):DIM * (2 + i)])
            return x + gate * y
        if "s1" in self.f:
            q, k, v, a, b = (self.lin(n, w) for w in self.w1.split(sizes, dim=0))
        else:
            q, k, v, a, b = self.lin(n, self.w1).split(sizes, dim=-1)
        if "noattn" in self.f:
            o = v
        else:
            u = lambda t: t.unflatten(-1, (HEADS, HD))  # noqa: E731
            o = attention(rot(rms(u(q), self.nq), cos, sin), rot(rms(u(k), self.nk), cos, sin), u(v))
        if "nomlp" in self.f:
            y = self.lin(o, self.w2[:, :DIM])
        elif "s2" in self.f:
            y = self.lin(o, self.w2[:, :DIM]) + self.lin(F.silu(a) * b, self.w2[:, DIM:])
        else:
            y = self.lin(torch.cat([o, F.silu(a) * b], dim=-1), self.w2)
        return x + gate * y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--txt", type=int, default=256)
    ap.add_argument("--modes", required=True)
    args = ap.parse_args()
    import coremltools as ct
    import coremltools.optimize.coreml as cto
    grid = args.res // 16
    s = grid * grid + args.txt
    args.out.mkdir(parents=True, exist_ok=True)
    for mode in args.modes.split(","):
        name = f"lin_r{args.res}_{mode}"
        if (args.out / f"{name}.mlmodelc").exists():
            continue
        torch.manual_seed(0)
        m = Block(mode, grid, args.txt).eval()
        ex = (torch.randn(1, s, DIM), torch.randn(1, 1, 3 * DIM) * 0.1, torch.randn(s, HD), torch.randn(s, HD))
        t0 = time.time()
        with torch.no_grad():
            tr = torch.jit.trace(m, ex, strict=False)
        ml = ct.convert(tr, inputs=[ct.TensorType(name=n, shape=t.shape) for n, t in
                                    zip(["hidden", "mod", "rope_cos", "rope_sin"], ex)],
                        outputs=[ct.TensorType(name="hidden_out")], minimum_deployment_target=ct.target.iOS18,
                        compute_precision=ct.precision.FLOAT16, convert_to="mlprogram", skip_model_load=True)
        ml = cto.linear_quantize_weights(ml, config=cto.OptimizationConfig(
            global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8")))
        pkg = args.out / f"{name}.mlpackage"
        ml.save(str(pkg))
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(args.out)], check=True,
                       stdout=subprocess.DEVNULL)
        subprocess.run(["rm", "-rf", str(pkg)])
        print(f"[lin] {name} {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
