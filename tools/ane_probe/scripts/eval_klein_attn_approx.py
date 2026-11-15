#!/usr/bin/env python3
"""Quality of approximate attention (fewer keys) for FLUX.2 Klein, PyTorch on MPS (bf16).

Default setting = the app's fast mode: 3 exact steps at 512, x2 upsample of the x0 estimate, re-noise, then ONE
step at 1024 in which the attention variant is applied. `--full` applies the variant to all 4 steps at 1024.

Variants (image keys/values only; text keys stay; queries are never reduced):
  exact
  kv{p}c[@a-b]       image K/V average-pooled p x p, +log(p*p) logit bias; optional block range a..b (0-24)
  focal_w{W}_p{P}    strips of 4 rows; full-res keys in a W-row window around the strip, pooled keys elsewhere
  win{W}             strips of 4 rows; only the W-row window (+ text), far keys dropped

Outputs <out>/<variant>_<prompt>.png and LPIPS / PSNR against `exact`.

NOTE: experimental and never run to completion — the 4B transformer did not fit next to other apps on the
24 GB Mac (the memory watchdog aborted it). The numbers in docs/FLUX2_KLEIN.md come from the Core ML route
instead: convert_flux2_klein_split.py --attn <variant> and sd3-ane-cli --klein 1 --lowres ...
"""
import argparse, json, math, re, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from run_flux2_klein_lowmem import klein_sigmas, start_watchdog, upsample_packed  # noqa: E402

STATE = {"mode": "exact", "n_txt": 256, "grid": 64}


def sdpa(q, k, v, bias=None):
    # q [H,Sq,D], k/v [H,K,D]
    return F.scaled_dot_product_attention(q[None], k[None], v[None], attn_mask=bias)[0]


def attend(q, k, v, block):
    """q,k,v: [1,S,H,D] (text first). Returns [1,S,H*D]."""
    mode, n_txt, g = STATE["mode"], STATE["n_txt"], STATE["grid"]
    q, k, v = (t[0].transpose(0, 1) for t in (q, k, v))        # [H,S,D]
    h, s, d = q.shape
    rng = None
    if "@" in mode:
        mode, r = mode.split("@")
        a, b = (int(x) for x in r.split("-"))
        rng = (a, b)
    if mode == "exact" or s != n_txt + g * g or (rng and not rng[0] <= block <= rng[1]):
        o = sdpa(q, k, v)
        return o.transpose(0, 1).flatten(1, 2)[None]

    def grid(x):   # [H, g*g, D] -> [H, D, g, g]
        return x.transpose(1, 2).reshape(h, d, g, g)

    def flat(x):   # [H, D, a, b] -> [H, a*b, D]
        return x.flatten(2).transpose(1, 2)

    kt, vt, kg, vg = k[:, :n_txt], v[:, :n_txt], grid(k[:, n_txt:]), grid(v[:, n_txt:])
    if m := re.fullmatch(r"kv(\d+)c", mode):
        p = int(m[1])
        kk = torch.cat([kt, flat(F.avg_pool2d(kg.float(), p).to(k.dtype))], 1)
        vv = torch.cat([vt, flat(F.avg_pool2d(vg.float(), p).to(v.dtype))], 1)
        bias = torch.zeros(kk.shape[1], device=q.device, dtype=q.dtype)
        bias[n_txt:] = math.log(p * p)
        return sdpa(q, kk, vv, bias).transpose(0, 1).flatten(1, 2)[None]
    m = re.fullmatch(r"focal_w(\d+)_p(\d+)", mode) or re.fullmatch(r"win(\d+)", mode)
    win, pool = int(m[1]), (int(m[2]) if m.lastindex == 2 else 0)
    strip = 4
    if pool:
        kp, vp = F.avg_pool2d(kg.float(), pool).to(k.dtype), F.avg_pool2d(vg.float(), pool).to(v.dtype)
    outs = [sdpa(q[:, :n_txt], k, v)]                         # text queries: all keys
    for a in range(0, g, strip):
        r0 = min(max(a - (win - strip) // 2, 0), g - win)
        if pool:
            r0 -= r0 % pool
        r1 = r0 + win
        ks, vs, n_far = [kt, flat(kg[:, :, r0:r1])], [vt, flat(vg[:, :, r0:r1])], 0
        if pool:
            for sl in (slice(0, r0 // pool), slice(r1 // pool, g // pool)):
                if sl.stop > sl.start:
                    ks.append(flat(kp[:, :, sl])), vs.append(flat(vp[:, :, sl]))
                    n_far += (sl.stop - sl.start) * (g // pool)
        kk, vv = torch.cat(ks, 1), torch.cat(vs, 1)
        bias = None
        if n_far:
            bias = torch.zeros(kk.shape[1], device=q.device, dtype=q.dtype)
            bias[-n_far:] = math.log(pool * pool)
        outs.append(sdpa(q[:, n_txt + a * g:n_txt + (a + strip) * g], kk, vv, bias))
    return torch.cat(outs, 1).transpose(0, 1).flatten(1, 2)[None]


class DoubleProc:
    def __init__(self, idx):
        self.idx = idx

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
        from diffusers.models.embeddings import apply_rotary_emb
        u = lambda t: t.unflatten(-1, (attn.heads, -1))  # noqa: E731
        q, k, v = attn.norm_q(u(attn.to_q(hidden_states))), attn.norm_k(u(attn.to_k(hidden_states))), u(attn.to_v(hidden_states))
        eq = attn.norm_added_q(u(attn.add_q_proj(encoder_hidden_states)))
        ek = attn.norm_added_k(u(attn.add_k_proj(encoder_hidden_states)))
        ev = u(attn.add_v_proj(encoder_hidden_states))
        q, k, v = torch.cat([eq, q], 1), torch.cat([ek, k], 1), torch.cat([ev, v], 1)
        q = apply_rotary_emb(q, image_rotary_emb, sequence_dim=1)
        k = apply_rotary_emb(k, image_rotary_emb, sequence_dim=1)
        o = attend(q, k, v, self.idx).to(q.dtype)
        t = encoder_hidden_states.shape[1]
        return attn.to_out[0](o[:, t:]), attn.to_add_out(o[:, :t])


class SingleProc:
    def __init__(self, idx):
        self.idx = idx

    def __call__(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None):
        from diffusers.models.embeddings import apply_rotary_emb
        hh = attn.to_qkv_mlp_proj(hidden_states)
        qkv, mlp = torch.split(hh, [3 * attn.inner_dim, attn.mlp_hidden_dim * attn.mlp_mult_factor], dim=-1)
        q, k, v = (t.unflatten(-1, (attn.heads, -1)) for t in qkv.chunk(3, dim=-1))
        q, k = attn.norm_q(q), attn.norm_k(k)
        q = apply_rotary_emb(q, image_rotary_emb, sequence_dim=1)
        k = apply_rotary_emb(k, image_rotary_emb, sequence_dim=1)
        o = attend(q, k, v, self.idx).to(q.dtype)
        return attn.to_out(torch.cat([o, attn.mlp_act_fn(mlp)], dim=-1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--embeds", type=Path, required=True)
    ap.add_argument("--bn", type=Path, required=True, help="vae_bn.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prompts", default="0,1,2,3,4,5,6")
    ap.add_argument("--variants", required=True)
    ap.add_argument("--full", action="store_true", help="4 steps at 1024, variant in every step")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    start_watchdog(3.0)
    from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel
    from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline as P
    from PIL import Image
    import lpips
    dev, dt = torch.device("mps"), torch.bfloat16
    tr = Flux2Transformer2DModel.from_pretrained(a.model, subfolder="transformer", torch_dtype=dt).to(dev).eval()
    for i, b in enumerate(tr.transformer_blocks):
        b.attn.set_processor(DoubleProc(i))
    for i, b in enumerate(tr.single_transformer_blocks):
        b.attn.set_processor(SingleProc(len(tr.transformer_blocks) + i))
    vae = AutoencoderKLFlux2.from_pretrained(a.model, subfolder="vae", torch_dtype=dt).to(dev).eval()
    bn = json.loads(a.bn.read_text())
    emb = torch.load(a.embeds)
    T = 256
    lp = lpips.LPIPS(net="alex", verbose=False)
    a.out.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def steps(lat, text, side, sig, mode):
        """lat [1,N,128] float64 numpy; Euler over sig; returns (lat, x0 of last step)."""
        STATE.update(mode=mode, grid=side)
        ids_t = P._prepare_text_ids(text).to(dev)
        ids_i = P._prepare_latent_ids(torch.zeros(1, 1, side, side)).to(dev)
        x0 = None
        for s in range(len(sig) - 1):
            v = tr(hidden_states=torch.from_numpy(lat).to(dev, dt), timestep=torch.tensor([sig[s]], device=dev, dtype=dt),
                   guidance=None, encoder_hidden_states=text, txt_ids=ids_t, img_ids=ids_i,
                   return_dict=False)[0].float().cpu().numpy().astype(np.float64)
            assert np.isfinite(v).all()
            x0 = lat - sig[s] * v
            lat = lat + (sig[s + 1] - sig[s]) * v
        return lat, x0

    @torch.no_grad()
    def decode(lat):
        side = int(lat.shape[1] ** 0.5)
        x = torch.from_numpy(lat).permute(0, 2, 1).reshape(1, 128, side, side).to(dev, dt)
        mean = vae.bn.running_mean.view(1, -1, 1, 1).to(dev, dt)
        std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(dev, dt)
        x = x * std + mean
        x = x.reshape(1, 32, 2, 2, side, side).permute(0, 1, 4, 2, 5, 3).reshape(1, 32, side * 2, side * 2)
        im = vae.decode(x, return_dict=False)[0]
        return ((im[0].float().cpu().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()

    to_t = lambda arr: torch.from_numpy(arr.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None]  # noqa: E731
    variants = a.variants.split(",")
    rows = {v: [] for v in variants}
    for pi in (int(x) for x in a.prompts.split(",")):
        text = emb[(T, pi)].to(dev, dt)
        g = torch.Generator(device="cpu").manual_seed(a.seed + pi)
        if a.full:
            start = torch.randn((1, 128, 64, 64), generator=g).reshape(1, 128, 4096).permute(0, 2, 1).numpy().astype(np.float64)
            sig = klein_sigmas(4096, 4)
        else:
            lat = torch.randn((1, 128, 32, 32), generator=g).reshape(1, 128, 1024).permute(0, 2, 1).numpy().astype(np.float64)
            _, x0 = steps(lat, text, 32, klein_sigmas(1024, 4)[:4], "exact")
            up = upsample_packed(x0, bn, "bicubic")
            sig = klein_sigmas(4096, 4)[3:]
            eps = torch.randn((1, 128, 64, 64), generator=g).reshape(1, 128, 4096).permute(0, 2, 1).numpy()
            start = (1 - sig[0]) * up + sig[0] * eps
        ref = None
        for vname in variants:
            t0 = time.time()
            out, _ = steps(start.copy(), text, 64, sig, vname)
            img = decode(out.astype(np.float32))
            Image.fromarray(img).save(a.out / f"{vname.replace('@', '_b')}_{pi}.png")
            if vname == "exact":
                ref = img
            d = lp(to_t(img), to_t(ref)).item() if ref is not None else float("nan")
            mse = ((img.astype(np.float32) - ref.astype(np.float32)) ** 2).mean()
            psnr = 99.0 if mse == 0 else 10 * math.log10(255 ** 2 / mse)
            rows[vname].append((d, psnr))
            print(f"[approx] prompt {pi} {vname}: LPIPS {d:.3f} PSNR {psnr:.1f} ({time.time() - t0:.1f}s)", flush=True)
    for vname, r in rows.items():
        print(f"[approx] MEAN {vname}: LPIPS {np.mean([x[0] for x in r]):.3f} (max {np.max([x[0] for x in r]):.3f}) "
              f"PSNR {np.mean([x[1] for x in r]):.1f}", flush=True)


if __name__ == "__main__":
    main()
