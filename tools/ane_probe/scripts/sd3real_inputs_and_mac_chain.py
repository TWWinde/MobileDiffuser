#!/usr/bin/env python3
"""(1) export: write ANEProbe --sd3real inputs (raw little-endian float32) into <dst>:
      latent.bin [1,16,L,L] (numpy RandomState(seed) noise == CLI NumPyRandomSource), text.bin [1,4096,1,154],
      mod.bin [steps,1536] = Core ML Conditioning output per timestep (run here via run_io_probe),
      sd3real.json {"sigmas", "latent", "timesteps"}
(2) chain: run the same 4-step Euler loop on the Mac with the Core ML stages, one run_io_probe process per
    stage per step (one model resident), identical update rule; writes mac_chain_latent.npy (final x0).

Usage: sd3real_inputs_and_mac_chain.py export <models_dir> <text.npz> <dst> [--latent 128 --seed 42]
       sd3real_inputs_and_mac_chain.py chain  <models_dir> <dst_with_inputs> <io_dir> <out.npy>
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PROBE = Path(__file__).resolve().parent.parent / "sd35m_probe/bin/run_io_probe"
PFX = "MultiModalDiffusionTransformer"


def probe(model, io, tag="mac", n=1):
    r = subprocess.run([str(PROBE), str(model), str(io), tag, str(n)], env=dict(os.environ, UNITS="ane"),
                       capture_output=True, text=True, timeout=900)
    if "ERROR" in r.stdout or r.returncode:
        raise RuntimeError(r.stdout + r.stderr)


def schedule(steps=4, shift=3.0):
    t = np.linspace(1.0, 0.0, steps + 1)
    sig = (shift * t / (1 + (shift - 1) * t)).astype(np.float32)
    return sig, (sig[:-1] * 1000).astype(np.float32)


def export(models, text, dst, L=128, seed=42):
    dst.mkdir(parents=True, exist_ok=True)
    io = dst.parent / (dst.name + "_io_tmp")
    io.mkdir(parents=True, exist_ok=True)
    d = np.load(text)
    sig, ts = schedule()
    np.random.RandomState(seed).standard_normal((1, 16, L, L)).astype(np.float32).tofile(dst / "latent.bin")
    d["hidden"].astype(np.float32).tofile(dst / "text.bin")
    mods = []
    for t in ts:
        d["pooled"].astype(np.float32).tofile(io / "in_pooled_text_embeddings.bin")
        np.array([t], np.float32).tofile(io / "in_timestep.bin")
        probe(models / f"{PFX}Conditioning.mlmodelc", io)
        mods.append(np.fromfile(io / "mac_modulation_inputs.bin", np.float32))
    np.stack(mods).astype(np.float32).tofile(dst / "mod.bin")
    (dst / "sd3real.json").write_text(json.dumps({"sigmas": [float(s) for s in sig], "latent": L,
                                                  "timesteps": [float(t) for t in ts], "seed": seed,
                                                  "text": str(text), "format": "raw little-endian float32"}))
    print("[export]", {f.name: f.stat().st_size for f in dst.iterdir()})


def chain(models, src, io, out):
    io.mkdir(parents=True, exist_ok=True)
    meta = json.loads((src / "sd3real.json").read_text())
    sig = np.array(meta["sigmas"], np.float32)
    L = meta["latent"]
    x = np.fromfile(src / "latent.bin", np.float32).reshape(1, 16, L, L)
    text = np.fromfile(src / "text.bin", np.float32)
    mod = np.fromfile(src / "mod.bin", np.float32).reshape(-1, 1536)
    den = x
    for s in range(len(sig) - 1):
        t0 = time.time()
        x.tofile(io / "in_latent_image_embeddings.bin")
        text.tofile(io / "in_token_level_text_embeddings.bin")
        mod[s].tofile(io / "in_modulation_inputs.bin")
        for k in range(25):
            probe(models / f"{PFX}Stage{k}.mlmodelc", io)
            if k < 24:
                os.replace(io / "mac_latent_image_embeddings_out.bin", io / "in_latent_image_embeddings.bin")
                os.replace(io / "mac_token_level_text_embeddings_out.bin", io / "in_token_level_text_embeddings.bin")
        v = np.fromfile(io / "mac_noise_pred.bin", np.float32).reshape(x.shape)
        if s == 0:
            np.save(out.parent / (out.stem + "_noise_step1.npy"), v)
        den = x - v * sig[s]
        d = (x - den) / sig[s]
        x = (x + d * (sig[s + 1] - sig[s])).astype(np.float32)
        print(f"[chain] step {s + 1} {time.time() - t0:.1f}s v absmax {np.abs(v).max():.3f} nonfinite {(~np.isfinite(v)).sum()}",
              flush=True)
    np.save(out, den.astype(np.float32))
    print("[chain] saved", out)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "export":
        export(Path(a[2]), Path(a[3]), Path(a[4]))
    else:
        chain(Path(a[2]), Path(a[3]), Path(a[4]), Path(a[5]))
