#!/usr/bin/env python3
"""WanBlockANE2: the FastWan2.2 TI2V-5B block stage for the ANE, phase 1b.

Subclass of wan_probe.WanBlockANE (same parameter names -> diffusers state dict loads strict=True,
then to_half_split()), with two changes:

A. Compact text cross-attention (exact). Zero-padded umT5 text projects to L real rows + (512 - L)
   identical pad rows. Stage input text [1,S=256,3072] holds rows 0..L-1 = real, row L = the pad row,
   the rest zeros; text_bias [1,1,1,S] = 0 (real), log(512 - L) (pad row), -1e4 (unused).
   scores = (q / sqrt(d)) k^T + text_bias -> softmax -> P V, query-chunked so one chunk's score tensor
   (heads * chunk * S * 2 bytes) is <= 50 MB. Build text/bias with wan22_parts.compact_text().
B. Norm guards (exact up to rounding), flags default on:
   rms_guard: RMSNorm of q/k in both attentions: y = x/8; y * rsqrt(mean(y*y) + eps/64) * w
   ln_guard : norm1/norm2/norm3: layer_norm(h/16, eps=eps/256), then affine / modulation as before.

Stage I/O: hidden [1,8190,3072], text [1,256,3072], text_bias [1,1,1,256], mod [1,6,3072],
           rope_cos [8190,128], rope_sin [8190,128] -> hidden_out [1,8190,3072]

Library only: from wan22_block import WanBlockANE2, xattn_chunks
"""
import math

import torch
import torch.nn.functional as F

from wan_probe import WanBlockANE, rot_half, chunked_attention

S_TXT = 256
SCORE_MB = 50e6


def xattn_chunks(n, heads=24, s=S_TXT, limit=SCORE_MB):
    return max(1, math.ceil(heads * n * s * 2 / limit))


class WanBlockANE2(WanBlockANE):
    def __init__(self, dim, ffn_dim, heads, eps=1e-6, q_chunks=64, n_tokens=8190, rms_guard=True, ln_guard=True):
        super().__init__(dim, ffn_dim, heads, eps=eps, cross_attn_norm=True, q_chunks=q_chunks, x_chunks=1,
                         variant="ffsplit")
        self.x_chunks = xattn_chunks(n_tokens, heads)
        self.rms_guard, self.ln_guard = rms_guard, ln_guard

    def rms(self, x, w):
        if self.rms_guard:
            y = x * 0.125
            return y * torch.rsqrt((y * y).mean(-1, keepdim=True) + self.eps / 64) * w
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + self.eps) * w

    def ln(self, h, weight=None, bias=None):
        if self.ln_guard:
            return F.layer_norm(h * 0.0625, (self.dim,), weight, bias, eps=self.eps / 256)
        return F.layer_norm(h, (self.dim,), weight, bias, eps=self.eps)

    def forward(self, hidden, text, text_bias, mod, rope_cos, rope_sin):
        e = self.scale_shift_table + mod
        shift, scale, gate, c_shift, c_scale, c_gate = (e[:, i:i + 1] for i in range(6))
        # self-attention
        a = self.attn1
        n = self.ln(hidden) * (1 + scale) + shift
        q = a.heads_first(self.rms(a.to_q(n), a.norm_q.weight))
        k = a.heads_first(self.rms(a.to_k(n), a.norm_k.weight))
        v = a.heads_first(a.to_v(n))
        q, k = rot_half(q, rope_cos, rope_sin), rot_half(k, rope_cos, rope_sin)
        o = chunked_attention(q, k, v, self.q_chunks)
        hidden = hidden + a.to_out[0](o.transpose(1, 2).flatten(2, 3)) * gate
        # cross-attention over the compact text
        c = self.attn2
        n = self.ln(hidden, self.norm2.weight, self.norm2.bias)
        q = c.heads_first(self.rms(c.to_q(n), c.norm_q.weight)) * (q.shape[-1] ** -0.5)
        kt = c.heads_first(self.rms(c.to_k(text), c.norm_k.weight)).transpose(-1, -2)
        v = c.heads_first(c.to_v(text))
        size = math.ceil(q.shape[2] / self.x_chunks)
        o = torch.cat([torch.matmul(torch.softmax(torch.matmul(qc, kt) + text_bias, dim=-1), v)
                       for qc in q.split(size, dim=2)], dim=2)
        hidden = hidden + c.to_out[0](o.transpose(1, 2).flatten(2, 3))
        # FFN
        n = self.ln(hidden) * (1 + c_scale) + c_shift
        return hidden + self.ffn(n) * c_gate
