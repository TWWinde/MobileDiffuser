#!/usr/bin/env python3
"""Small (non-block) parts of the FastWan2.2 TI2V-5B transformer in plain torch, ported from diffusers
0.34 WanTransformer3DModel (installed) with the diffusers 0.35 expand_timesteps (per-token timestep) path.

Weights: coreml_wan22_5b_480x832_81f/small_parts.safetensors (fp32; condition_embedder.*, patch_embedding.*,
scale_shift_table, proj_out.*; norm_out has no parameters).

  parts = WanParts.from_file(path)
  text3072              = parts.text(text_embeds)            # [1,512,4096] -> [1,512,3072]
  mod, shift, scale, temb = parts.time(t)                    # t: scalar (e.g. 1000.) -> mod [1,6,3072],
                                                             #    head shift/scale [1,1,3072], temb [1,3072]
  tokens                = parts.patchify(latent)             # [1,48,F,H,W] -> [1,F*H/2*W/2,3072]
  velocity              = parts.head(tokens, shift, scale, (F, H, W))   # -> [1,48,F,H,W]
  text256, text_bias    = compact_text(text3072, L)          # compact cross-attention inputs (S = 256)

expand_timesteps: this checkpoint's model_index.json sets expand_timesteps=true, i.e. diffusers >= 0.35
passes a timestep per token ([1,N]); for text-to-video every token gets the same t. time_per_token()
implements that path; test() checks it equals the scalar path (all rows identical), so the stages take one
shared mod [1,6,3072].

Usage (python = sd35m-env/bin/python):
  wan22_parts.py test --weights STAGE/small_parts.safetensors
     strict loads into diffusers modules + exactness of WanParts vs a stock WanTransformer3DModel(num_layers=0)
     at the real 21x30x52 latent, + expand_timesteps equivalence.
"""
import argparse, json, math, sys

import torch
import torch.nn as nn
import torch.nn.functional as F

DIM, FREQ, TEXT_DIM, CIN, PATCH = 3072, 256, 4096, 48, (1, 2, 2)


def timestep_sincos(t, dim=FREQ):
    """diffusers Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0) -> [B, 256] = [cos | sin]."""
    t = t.reshape(-1).float()
    half = dim // 2
    ex = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
    e = t[:, None] * ex[None]
    return torch.cat([torch.cos(e), torch.sin(e)], dim=-1)


class WanParts(nn.Module):
    def __init__(self):
        super().__init__()
        self.te1, self.te2 = nn.Linear(FREQ, DIM), nn.Linear(DIM, DIM)          # time_embedder.linear_1/2
        self.tproj = nn.Linear(DIM, 6 * DIM)                                     # time_proj
        self.tx1, self.tx2 = nn.Linear(TEXT_DIM, DIM), nn.Linear(DIM, DIM)      # text_embedder.linear_1/2
        self.patch = nn.Conv3d(CIN, DIM, kernel_size=PATCH, stride=PATCH)
        self.proj_out = nn.Linear(DIM, CIN * math.prod(PATCH))
        self.sst = nn.Parameter(torch.zeros(1, 2, DIM))                          # head scale_shift_table

    MAP = {"condition_embedder.time_embedder.linear_1": "te1", "condition_embedder.time_embedder.linear_2": "te2",
           "condition_embedder.time_proj": "tproj", "condition_embedder.text_embedder.linear_1": "tx1",
           "condition_embedder.text_embedder.linear_2": "tx2", "patch_embedding": "patch", "proj_out": "proj_out"}

    @classmethod
    def from_state_dict(cls, sd):
        m = cls()
        new = {}
        for k, v in sd.items():
            if k == "scale_shift_table":
                new["sst"] = v
                continue
            mod, leaf = k.rsplit(".", 1)
            new[f"{cls.MAP[mod]}.{leaf}"] = v
        m.load_state_dict({k: v.float() for k, v in new.items()}, strict=True)
        return m.eval()

    @classmethod
    def from_file(cls, path):
        from safetensors.torch import load_file
        return cls.from_state_dict(load_file(path))

    def text(self, x):                      # PixArtAlphaTextProjection(act gelu_tanh)
        return self.tx2(F.gelu(self.tx1(x), approximate="tanh"))

    def _time(self, t):
        temb = self.te2(F.silu(self.te1(timestep_sincos(t))))   # TimestepEmbedding (silu)
        return temb, self.tproj(F.silu(temb))

    def time(self, t):
        """scalar timestep -> mod [1,6,3072] (= block temb), head shift, scale [1,1,3072], temb [1,3072]."""
        temb, tp = self._time(torch.as_tensor([float(t)]))
        mod = tp.unflatten(1, (6, -1))
        shift, scale = (self.sst + temb.unsqueeze(1)).chunk(2, dim=1)
        return mod, shift, scale, temb

    def time_per_token(self, t_tokens):
        """diffusers 0.35 expand_timesteps path: t_tokens [1,S] -> mod [1,S,6,3072], shift/scale [1,S,3072]."""
        S = t_tokens.shape[1]
        temb, tp = self._time(t_tokens.flatten())
        temb, tp = temb.unflatten(0, (-1, S)), tp.unflatten(0, (-1, S))
        mod = tp.unflatten(2, (6, -1))
        shift, scale = (self.sst.unsqueeze(0) + temb.unsqueeze(2)).chunk(2, dim=2)
        return mod, shift.squeeze(2), scale.squeeze(2), temb

    def patchify(self, latent):
        return self.patch(latent).flatten(2).transpose(1, 2)

    def head(self, x, shift, scale, latent_fhw):
        Fr, Hh, Ww = latent_fhw
        pt, ph, pw = PATCH
        x = F.layer_norm(x.float(), (DIM,), eps=1e-6) * (1 + scale) + shift
        x = self.proj_out(x)
        x = x.reshape(1, Fr // pt, Hh // ph, Ww // pw, pt, ph, pw, -1).permute(0, 7, 1, 4, 2, 5, 3, 6)
        return x.flatten(6, 7).flatten(4, 5).flatten(2, 3)


def compact_text(text512, L, S=256, unused_bias=-1e4):
    """Projected zero-padded text [1,512,3072] + real length L -> (text [1,S,3072], text_bias [1,1,1,S]).
    Rows 0..L-1 real, row L = the (single) pad row, rest zeros; bias 0 / log(512 - L) / unused_bias.
    Exact for softmax attention: the 512 - L identical pad keys/values equal one key with weight 512 - L."""
    T = text512.shape[1]
    assert 0 < L <= S - 1 and L < T, L
    pad = text512[:, L:]
    dev = float((pad - pad[:, :1]).abs().max())   # identical up to GEMM blocking differences
    assert dev <= 1e-5 * max(1.0, float(pad.abs().max())), f"pad rows are not identical (max dev {dev})"
    text = torch.zeros(1, S, text512.shape[2], dtype=text512.dtype)
    text[:, :L + 1] = text512[:, :L + 1]
    bias = torch.full((1, 1, 1, S), float(unused_bias), dtype=text512.dtype)
    bias[..., :L] = 0.0
    bias[..., L] = math.log(T - L)
    return text, bias


def strict_load_report(path):
    """Load the file strictly into the stock diffusers modules (proves key coverage)."""
    from safetensors.torch import load_file
    from diffusers.models.transformers.transformer_wan import WanTimeTextImageEmbedding
    sd = load_file(path)
    rep = {}
    ce = WanTimeTextImageEmbedding(DIM, FREQ, 6 * DIM, TEXT_DIM)
    sub = {k[len("condition_embedder."):]: v for k, v in sd.items() if k.startswith("condition_embedder.")}
    ce.load_state_dict(sub, strict=True)
    rep["condition_embedder"] = len(sub)
    pe = nn.Conv3d(CIN, DIM, PATCH, PATCH)
    sub = {k[len("patch_embedding."):]: v for k, v in sd.items() if k.startswith("patch_embedding.")}
    pe.load_state_dict(sub, strict=True)
    rep["patch_embedding"] = len(sub)
    po = nn.Linear(DIM, CIN * 4)
    sub = {k[len("proj_out."):]: v for k, v in sd.items() if k.startswith("proj_out.")}
    po.load_state_dict(sub, strict=True)
    rep["proj_out"] = len(sub)
    assert sd["scale_shift_table"].shape == (1, 2, DIM)
    rep["scale_shift_table"] = 1
    from diffusers.models.normalization import FP32LayerNorm
    rep["norm_out_params"] = len(list(FP32LayerNorm(DIM, 1e-6, elementwise_affine=False).parameters()))
    covered = sum(v for k, v in rep.items() if k != "norm_out_params")
    rep.update(total_tensors=len(sd), covered=covered, all_covered=covered == len(sd))
    rep["max_abs"] = {k: float(v.abs().max()) for k, v in sd.items()}
    return rep


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm()).item()


@torch.no_grad()
def cmd_test(a):
    from safetensors.torch import load_file
    from diffusers.models.transformers.transformer_wan import WanTransformer3DModel
    res = dict(strict=strict_load_report(a.weights))
    print(json.dumps({k: v for k, v in res["strict"].items() if k != "max_abs"}), flush=True)
    sd = load_file(a.weights)
    stock = WanTransformer3DModel(patch_size=PATCH, num_attention_heads=24, attention_head_dim=128, in_channels=CIN,
                                  out_channels=CIN, text_dim=TEXT_DIM, freq_dim=FREQ, ffn_dim=14336, num_layers=0,
                                  cross_attn_norm=True, qk_norm="rms_norm_across_heads", eps=1e-6).float().eval()
    stock.load_state_dict(sd, strict=True)    # zero blocks: the non-block keys are exactly the state dict
    parts = WanParts.from_state_dict(sd)
    g = torch.Generator().manual_seed(42)
    lat = torch.randn(1, CIN, 21, 30, 52, generator=g)
    txt = torch.randn(1, 512, TEXT_DIM, generator=g) * 0.1
    for t in (1000.0, 757.0, 522.0):
        ref = stock(lat, torch.tensor([t]), txt, return_dict=False)[0]
        mod, shift, scale, temb = parts.time(t)
        out = parts.head(parts.patchify(lat), shift, scale, (21, 30, 52))
        # block-side pieces vs the stock condition_embedder
        temb_s, tproj_s, txt_s, _ = stock.condition_embedder(torch.tensor([t]), txt)
        r = dict(head_path_rel=rel(out, ref), head_path_maxabs=float((out - ref).abs().max()),
                 mod_rel=rel(mod, tproj_s.unflatten(1, (6, -1))), text_rel=rel(parts.text(txt), txt_s),
                 temb_rel=rel(temb, temb_s), mod_maxabs=float(mod.abs().max()), shift_maxabs=float(shift.abs().max()),
                 scale_maxabs=float(scale.abs().max()))
        # expand_timesteps: 16 tokens all at t (each token is computed independently)
        modp, shp, scp, _ = parts.time_per_token(torch.full((1, 16), t))
        r["expand_vs_scalar_mod_maxabs"] = float((modp - mod.unsqueeze(1)).abs().max())
        r["expand_vs_scalar_shift_maxabs"] = float((shp - shift).abs().max())
        r["expand_vs_scalar_scale_maxabs"] = float((scp - scale).abs().max())
        res[f"t{int(t)}"] = r
        print(f"t={t}: {json.dumps(r)}", flush=True)
    if a.out:
        open(a.out, "w").write(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("test")
    c.add_argument("--weights", required=True)
    c.add_argument("--out")
    a = ap.parse_args()
    {"test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    main()
