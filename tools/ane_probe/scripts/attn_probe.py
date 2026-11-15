#!/usr/bin/env python3
"""Attention cost breakdown / speed-up probe for one FLUX.2 Klein single-stream block on the ANE.

Random weights, int8, static shapes, text tokens first then a GxG image grid (row-major).

Modes
  q{n}            exact attention, n query chunks (baseline)
  noattn          attention removed (v passed through)
  qkonly{n}       only Q.K^T per chunk (scores sliced to D columns), no softmax, no P.V
  qksm{n}         Q.K^T + softmax, no P.V
  focal_w{W}_p{P}_s{S}
                  image queries in strips of S rows; each strip sees text keys + full-res keys of a
                  W-row window around it + PxP average-pooled keys (log(P*P) logit bias) for the rest.
                  Text queries see all keys.
  focalx_...      same, but far keys are dropped instead of pooled (pure local window + text)

Usage: attn_probe.py OUT_DIR --res 1024 --txt 256 --modes q16,noattn,...
"""
import argparse, math, re, subprocess, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DIM, HEADS, HEAD_DIM = 3072, 24, 128


def exact(q, k, v, n, stop="", bias=None):
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # [B,H,S,D]
    kt = k.transpose(-1, -2)
    size = math.ceil(q.shape[2] / n)
    outs = []
    for qc in q.split(size, dim=2):
        s = torch.matmul(qc * HEAD_DIM ** -0.5, kt)
        if bias is not None:
            s = s + bias
        if stop == "qk":
            outs.append(s[..., :HEAD_DIM])
        elif stop == "sm":
            outs.append(torch.softmax(s, dim=-1)[..., :HEAD_DIM])
        else:
            outs.append(torch.matmul(torch.softmax(s, dim=-1), v))
    return torch.cat(outs, dim=2).transpose(1, 2).flatten(2, 3)


def focal(q, k, v, n_txt, grid, win, pool, strip, drop_far=False, txt_chunks=1):
    """q,k,v: [1,S,H,D]. Returns [1,S,H*D]."""
    h, d = q.shape[2], q.shape[3]
    q = q[0].transpose(0, 1) * d ** -0.5                     # [H,S,D]
    kt = k[0].permute(1, 2, 0)                               # [H,D,S]
    vt = v[0].permute(1, 2, 0)                               # [H,D,S]
    kt_txt, vt_txt = kt[:, :, :n_txt], vt[:, :, :n_txt]
    kg = kt[:, :, n_txt:].reshape(h, d, grid, grid)
    vg = vt[:, :, n_txt:].reshape(h, d, grid, grid)
    if not drop_far:
        kp, vp = F.avg_pool2d(kg, pool), F.avg_pool2d(vg, pool)
    outs = []
    # text queries: all full-resolution keys
    qt = q[:, :n_txt]
    outs.append(torch.matmul(torch.softmax(torch.matmul(qt, kt), dim=-1), vt.transpose(1, 2)))
    for a in range(0, grid, strip):
        r0 = min(max(a - (win - strip) // 2, 0), grid - win)
        r0 -= r0 % pool
        r1 = r0 + win
        ks = [kt_txt, kg[:, :, r0:r1].reshape(h, d, -1)]
        vs = [vt_txt, vg[:, :, r0:r1].reshape(h, d, -1)]
        n_far = 0
        if not drop_far:
            for sl in (slice(0, r0 // pool), slice(r1 // pool, grid // pool)):
                if sl.stop > sl.start:
                    ks.append(kp[:, :, sl].reshape(h, d, -1))
                    vs.append(vp[:, :, sl].reshape(h, d, -1))
                    n_far += (sl.stop - sl.start) * (grid // pool)
        kk, vv = torch.cat(ks, dim=2), torch.cat(vs, dim=2)
        s = torch.matmul(q[:, n_txt + a * grid:n_txt + (a + strip) * grid], kk)
        if n_far:
            bias = torch.zeros(kk.shape[2])
            bias[-n_far:] = math.log(pool * pool)
            s = s + bias
        outs.append(torch.matmul(torch.softmax(s, dim=-1), vv.transpose(1, 2)))
    o = torch.cat(outs, dim=1)                               # [H,S,D]
    return o.transpose(0, 1).flatten(1, 2).unsqueeze(0)


def approx_attention(mode, q, k, v, n_txt, grid, n_chunks):
    """ANE-friendly approximate attention used by the real-weight converter (`--attn`).
    kv{p}c: image K/V average-pooled p x p with a log(p*p) logit bias; focal_w{W}_p{P}: see focal()."""
    if g := re.fullmatch(r"kv(\d+)c", mode):
        p, h, d = int(g[1]), q.shape[2], q.shape[3]

        def pool(x):
            xi = x[0, n_txt:].permute(1, 2, 0).reshape(h, d, grid, grid)
            xi = F.avg_pool2d(xi, p).reshape(h, d, -1).permute(2, 0, 1).unsqueeze(0)
            return torch.cat([x[:, :n_txt], xi], dim=1)
        kk, vv = pool(k), pool(v)
        bias = torch.zeros(kk.shape[1])
        bias[n_txt:] = math.log(p * p)
        return exact(q, kk, vv, n_chunks, bias=bias)
    if g := re.fullmatch(r"focal_w(\d+)_p(\d+)", mode):
        return focal(q, k, v, n_txt, grid, int(g[1]), int(g[2]), 4)
    raise ValueError(mode)


class Proc:
    def __init__(self, mode, n_txt, grid):
        self.mode, self.n_txt, self.grid = mode, n_txt, grid

    def attend(self, q, k, v):
        m = self.mode
        if m == "noattn":
            return v.flatten(2, 3)
        if g := re.fullmatch(r"smT(\d+)", m):   # scores transposed: softmax over axis -2
            qh, kh, vh = (t.transpose(1, 2) for t in (q, k, v))     # [B,H,S,D]
            vt = vh.transpose(-1, -2)                               # [B,H,D,K]
            size = math.ceil(qh.shape[2] / int(g[1]))
            outs = [torch.matmul(vt, torch.softmax(torch.matmul(kh, (qc * HEAD_DIM ** -0.5).transpose(-1, -2)), dim=-2))
                    for qc in qh.split(size, dim=2)]                # each [B,H,D,Sq]
            return torch.cat(outs, dim=3).permute(0, 3, 1, 2).flatten(2, 3)
        if g := re.fullmatch(r"r3_(\d+)", m):    # rank-3 tensors, heads as batch
            qh, kh, vh = (t[0].transpose(0, 1) for t in (q, k, v))   # [H,S,D]
            kt = kh.transpose(1, 2)
            size = math.ceil(qh.shape[1] / int(g[1]))
            o = torch.cat([torch.matmul(torch.softmax(torch.matmul(qc * HEAD_DIM ** -0.5, kt), dim=-1), vh)
                           for qc in qh.split(size, dim=1)], dim=1)
            return o.transpose(0, 1).flatten(1, 2).unsqueeze(0)
        if g := re.fullmatch(r"kc_(\d+)", m):    # keys on the channel axis: [H,K,1,Sq], softmax dim=1
            qh, kh, vh = (t[0].transpose(0, 1) for t in (q, k, v))   # [H,S,D]
            vt = vh.transpose(1, 2)                                  # [H,D,K]
            size = math.ceil(qh.shape[1] / int(g[1]))
            outs = []
            for qc in qh.split(size, dim=1):
                sc = torch.matmul(kh, (qc * HEAD_DIM ** -0.5).transpose(1, 2))   # [H,K,Sq]
                pr = torch.softmax(sc.unsqueeze(2), dim=1).squeeze(2)
                outs.append(torch.matmul(vt, pr))                    # [H,D,Sq]
            return torch.cat(outs, dim=2).permute(2, 0, 1).flatten(1, 2).unsqueeze(0)
        if g := re.fullmatch(r"hsplit(\d+)_(\d+)", m):   # heads split in groups, each group its own chunked attention
            n_g, n_c = int(g[1]), int(g[2])
            outs = [exact(a_, b_, c_, n_c) for a_, b_, c_ in zip(q.chunk(n_g, 2), k.chunk(n_g, 2), v.chunk(n_g, 2))]
            return torch.cat(outs, dim=2)
        if g := re.fullmatch(r"(expsum|expmax|expbound)(\d+)", m):
            # softmax unrolled: normalise after P.V, on the [.., D] result instead of the [.., K] scores
            qh, kh, vh = (t.transpose(1, 2) for t in (q, k, v))
            kt = kh.transpose(-1, -2)
            size = math.ceil(qh.shape[2] / int(g[2]))
            outs = []
            for qc in qh.split(size, dim=2):
                sc = torch.matmul(qc * HEAD_DIM ** -0.5, kt)
                if g[1] == "expmax":
                    sc = sc - sc.amax(dim=-1, keepdim=True)
                e = torch.exp(sc)
                outs.append(torch.matmul(e, vh) / e.sum(dim=-1, keepdim=True))
            return torch.cat(outs, dim=2).transpose(1, 2).flatten(2, 3)
        if m == "prep":      # keep q/k norm + RoPE alive, no score matrix
            return (v + q + k).flatten(2, 3)
        if m == "norope":    # exact attention maths but RoPE skipped (cost of RoPE)
            return exact(q, k, v, 16)
        if g := re.fullmatch(r"kvpool(\d+)", m):
            p_, h_, d_ = int(g[1]), q.shape[2], q.shape[3]
            def pool(x):
                xi = x[0, self.n_txt:].permute(1, 2, 0).reshape(h_, d_, self.grid, self.grid)
                xi = F.avg_pool2d(xi, p_).reshape(h_, d_, -1).permute(2, 0, 1).unsqueeze(0)
                return torch.cat([x[:, :self.n_txt], xi], dim=1)
            return exact(q, pool(k), pool(v), 16)
        if g := re.fullmatch(r"q(\d+)", m):
            return exact(q, k, v, int(g[1]))
        if g := re.fullmatch(r"qkonly(\d+)", m):
            return exact(q, k, v, int(g[1]), "qk")
        if g := re.fullmatch(r"qksm(\d+)", m):
            return exact(q, k, v, int(g[1]), "sm")
        if g := re.fullmatch(r"focal(x?)_w(\d+)_p(\d+)_s(\d+)", m):
            return focal(q, k, v, self.n_txt, self.grid, int(g[2]), int(g[3]), int(g[4]), drop_far=bool(g[1]))
        raise ValueError(m)

    def __call__(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None):
        from diffusers.models.embeddings import apply_rotary_emb
        h = attn.to_qkv_mlp_proj(hidden_states)
        qkv, mlp = torch.split(h, [3 * attn.inner_dim, attn.mlp_hidden_dim * attn.mlp_mult_factor], dim=-1)
        q, k, v = (t.unflatten(-1, (attn.heads, -1)) for t in qkv.chunk(3, dim=-1))
        q, k = attn.norm_q(q), attn.norm_k(k)
        if self.mode.startswith("rope"):
            # half-split pair layout: dims [0:D/2] = real parts, [D/2:D] = imaginary parts (a fixed
            # permutation of the head dims of q and k, which leaves q.k unchanged)
            kind, self_mode = self.mode[4], self.mode
            cos, sin = image_rotary_emb
            cos, sin = cos[None, :, None, :], sin[None, :, None, :]
            hd = q.shape[-1] // 2

            def rot(x):
                xr, xi = x[..., :hd], x[..., hd:]
                if kind == "A":
                    return x * cos + torch.cat([-xi, xr], dim=-1) * sin
                if kind == "B":
                    c, s_ = cos[..., :hd], sin[..., :hd]
                    return torch.cat([xr * c - xi * s_, xi * c + xr * s_], dim=-1)
                return x * cos + torch.cat([xi, xr], dim=-1) * sin   # C: sign folded into the sin input
            q, k = rot(q), rot(k)
            self.mode = self_mode.split("_", 1)[1] if "_" in self_mode else "q16"
            o = self.attend(q, k, v)
            self.mode = self_mode
            return attn.to_out(torch.cat([o, attn.mlp_act_fn(mlp)], dim=-1))
        if self.mode != "norope":
            q = apply_rotary_emb(q, image_rotary_emb, sequence_dim=1)
            k = apply_rotary_emb(k, image_rotary_emb, sequence_dim=1)
        o = self.attend(q, k, v)
        return attn.to_out(torch.cat([o, attn.mlp_act_fn(mlp)], dim=-1))


class Probe(nn.Module):
    def __init__(self, mode, n_txt, grid):
        super().__init__()
        from diffusers.models.transformers.transformer_flux2 import Flux2SingleTransformerBlock
        self.block = Flux2SingleTransformerBlock(DIM, HEADS, HEAD_DIM, mlp_ratio=3.0)
        self.block.attn.set_processor(Proc(mode, n_txt, grid))

    def forward(self, hs, mod, cos, sin):
        return self.block(hs, None, mod, image_rotary_emb=(cos, sin))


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
        name = f"klein_single_r{args.res}_t{args.txt}_{mode}"
        if (args.out / f"{name}.mlmodelc").exists():
            continue
        torch.manual_seed(0)
        mod = Probe(mode, args.txt, grid).eval()
        ex = (torch.randn(1, s, DIM), torch.randn(1, 1, 3 * DIM) * 0.1, torch.randn(s, HEAD_DIM), torch.randn(s, HEAD_DIM))
        t0 = time.time()
        with torch.no_grad():
            traced = torch.jit.trace(mod, ex, strict=False)
        ml = ct.convert(traced, inputs=[ct.TensorType(name=n, shape=t.shape) for n, t in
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
        print(f"[attn] {name} {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
