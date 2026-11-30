#!/usr/bin/env python3
"""PyTorch fp32 CPU reference for the SD3.5M 4-step student with the CLI's exact inputs.

  * conditioning: npz from encode_sd3_prompts_coreml.py (CLIP-only, T5 slot zero, 154 tokens)
  * noise       : numpy legacy RandomState(seed).standard_normal([1,16,L,L]) -> float32, which is what
                  the Swift NumPyRandomSource (MT19937 + polar Box-Muller, cached 2nd gaussian) yields
  * schedule    : sigmas = shift*t/(1+(shift-1)t), t = linspace(1,0,steps+1), shift 3 -> [1,.9,.75,.5,0];
                  timestep = 1000*sigma; Euler x <- x + (sigma_next - sigma) * v  (== diffusers
                  FlowMatchEulerDiscreteScheduler.set_timesteps(sigmas=[1,.75,.5,.25]) with shift 3)
  * model       : stock diffusers SD3Transformer2DModel (stock attention + stock RMSNorm), fp32

Saves per-block inputs/outputs of the hooked steps, temb of every step, per-step absmax of every
Linear output and block output (fp16 overflow assessment), noise_pred of every step and the final
latent (= x0 estimate of the last step, what the Swift pipeline decodes).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", type=Path, required=True)
    ap.add_argument("--text", type=Path, required=True, help="npz with hidden/pooled")
    ap.add_argument("--latent", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--run-steps", type=int, default=None, help="stop after this many steps (default all)")
    ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--hook-steps", default="0")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    hook_steps = {int(s) for s in args.hook_steps.split(",") if s.strip()}

    from diffusers import SD3Transformer2DModel
    t0 = time.time()
    model = SD3Transformer2DModel.from_pretrained(str(args.student), torch_dtype=torch.float32,
                                                  low_cpu_mem_usage=True).eval()
    print(f"[load] {time.time() - t0:.1f}s attn processor {type(model.transformer_blocks[0].attn.processor).__name__}",
          flush=True)

    d = np.load(args.text)
    hidden = torch.from_numpy(d["hidden"]).float().squeeze(2).transpose(1, 2).contiguous()  # [1,154,4096]
    pooled = torch.from_numpy(d["pooled"]).float().reshape(1, 2048)
    L = args.latent
    noise = np.random.RandomState(args.seed).standard_normal((1, 16, L, L)).astype(np.float32)
    np.save(args.out / "noise.npy", noise)
    t = np.linspace(1.0, 0.0, args.steps + 1)
    sigmas = (args.shift * t / (1 + (args.shift - 1) * t)).astype(np.float32)
    timesteps = (sigmas[:-1] * 1000.0).astype(np.float32)
    print(f"[schedule] sigmas {sigmas.tolist()} timesteps {timesteps.tolist()}", flush=True)

    state = {"step": -1}
    absmax: dict[str, list] = {}
    saved: dict[str, np.ndarray] = {}

    def rec(name, x):
        if x is None:
            return
        absmax.setdefault(name, [None] * args.steps)
        absmax[name][state["step"]] = float(x.detach().abs().max())

    handles = []
    for i, blk in enumerate(model.transformer_blocks):
        def pre(mod, a, kw, i=i):
            if state["step"] in hook_steps:
                saved[f"s{state['step']}_b{i}_in_img"] = kw["hidden_states"].numpy().copy()
                saved[f"s{state['step']}_b{i}_in_txt"] = kw["encoder_hidden_states"].numpy().copy()

        def post(mod, a, kw, out, i=i):
            txt, img = out
            rec(f"block{i}.img_out", img); rec(f"block{i}.txt_out", txt)
            if state["step"] in hook_steps:
                saved[f"s{state['step']}_b{i}_out_img"] = img.numpy().copy()
                if txt is not None:
                    saved[f"s{state['step']}_b{i}_out_txt"] = txt.numpy().copy()
        handles.append(blk.register_forward_pre_hook(pre, with_kwargs=True))
        handles.append(blk.register_forward_hook(post, with_kwargs=True))
        for n, m in blk.named_modules():
            if isinstance(m, torch.nn.Linear) or n.endswith(("norm_q", "norm_k", "norm_added_q", "norm_added_k")):
                handles.append(m.register_forward_hook(lambda mod, a, out, nm=f"block{i}.{n}": rec(nm, out)))
                if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in ("to_q", "to_k", "add_q_proj", "add_k_proj"):
                    # mean over head_dim of x^2 per head (what RMSNorm squares) -> fp16 overflow indicator
                    def msq(mod, a, out, nm=f"block{i}.{n}.meansq_max"):
                        y = out.detach().view(out.shape[0], out.shape[1], 24, 64)
                        rec(nm, (y * y).mean(-1))
                    handles.append(m.register_forward_hook(msq))
    for nm, m in [("pos_embed", model.pos_embed), ("context_embedder", model.context_embedder),
                  ("time_text_embed", model.time_text_embed), ("norm_out", model.norm_out), ("proj_out", model.proj_out)]:
        handles.append(m.register_forward_hook(lambda mod, a, out, nm=nm: rec(nm, out)))

    x = torch.from_numpy(noise)
    n_run = args.run_steps or args.steps
    timing = []
    with torch.no_grad():
        for s in range(n_run):
            state["step"] = s
            ts = torch.tensor([timesteps[s]], dtype=torch.float32)
            temb = model.time_text_embed(ts, pooled)
            saved[f"s{s}_temb"] = temb.numpy().copy()
            tf = time.time()
            v = model(hidden_states=x, encoder_hidden_states=hidden, pooled_projections=pooled,
                      timestep=ts, return_dict=False)[0]
            timing.append(time.time() - tf)
            saved[f"s{s}_noise_pred"] = v.numpy().copy()
            if s in hook_steps:
                saved[f"s{s}_latent_in"] = x.numpy().copy()
            x0 = x - sigmas[s] * v
            x = x + (sigmas[s + 1] - sigmas[s]) * v
            print(f"[step {s}] t={timesteps[s]:.1f} sigma={sigmas[s]:.3f}->{sigmas[s+1]:.3f} forward {timing[-1]:.1f}s "
                  f"v absmax {float(v.abs().max()):.3f}", flush=True)
    np.save(args.out / "final_x0.npy", x0.numpy())
    for k, v in saved.items():
        np.save(args.out / f"{k}.npy", v)
    (args.out / "absmax.json").write_text(json.dumps(absmax))
    (args.out / "meta.json").write_text(json.dumps({"sigmas": sigmas.tolist(), "timesteps": timesteps.tolist(),
                                                     "forward_s": timing, "latent": L, "seed": args.seed,
                                                     "text": str(args.text), "steps_run": n_run}))
    print(f"[done] saved {len(saved)} arrays to {args.out}", flush=True)


if __name__ == "__main__":
    main()
