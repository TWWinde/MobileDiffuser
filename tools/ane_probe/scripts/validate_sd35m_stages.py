#!/usr/bin/env python3
"""Validate split SD3.5M Core ML stages against the torch fp32 reference activations written by
ref_sd35m_torch.py. Every stage runs in its own process (native run_io_probe binary: loads ONE
model, 1 warm-up + N timed predictions, dumps outputs) -> never more than one model resident.

Modes:
  isolated : each stage gets the TORCH inputs of its block -> per-stage error
  chain    : Stage0..24 fed with the previous Core ML stage outputs -> accumulated error

Usage: validate_sd35m_stages.py --ref REF --models DIR --text NPZ --io IO [--mode isolated|chain]
       [--units ane] [--stages cond,0,1,...] [--step 0] [--n 3] [--out results.json]
"""
import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np

PROBE = Path(__file__).resolve().parent.parent / "sd35m_probe/bin/run_io_probe"
PFX = "MultiModalDiffusionTransformer"


def stats(x, ref):
    x = x.astype(np.float64).ravel(); y = ref.astype(np.float64).ravel()
    fin = np.isfinite(x)
    d = x[fin] - y[fin]
    return dict(relL2=float(np.linalg.norm(d) / np.linalg.norm(y[fin])) if fin.any() else None,
                maxabs_err=float(np.abs(d).max()) if fin.any() else None,
                nan=int(np.isnan(x).sum()), inf=int(np.isinf(x).sum()),
                coreml_absmax=float(np.abs(x[fin]).max()) if fin.any() else None,
                torch_absmax=float(np.abs(y).max()))


def run_probe(model: Path, io: Path, tag: str, units: str, n: int, timeout=900):
    env = dict(os.environ, UNITS=units)
    t0 = time.time()
    try:
        r = subprocess.run([str(PROBE), str(model), str(io), tag, str(n)], env=env, capture_output=True,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": f"timeout after {timeout}s (killed)"}
    out = r.stdout
    info = {"wall_s": round(time.time() - t0, 2)}
    m = re.search(r"load ([\d.]+)s\s+peakRSS (\d+)", out); info["load_s"] = float(m.group(1)) if m else None
    m = re.search(r"first predict ([\d.]+) ms", out); info["first_ms"] = float(m.group(1)) if m else None
    m = re.search(r"predict median ([\d.]+) ms\s+min ([\d.]+).*peakRSS (\d+)", out)
    if m:
        info.update(median_ms=float(m.group(1)), min_ms=float(m.group(2)), peak_rss_mb=int(m.group(3)))
    if "ERROR" in out or r.returncode:
        info["error"] = (out + r.stderr)[-2000:]
    return info


def write_in(io: Path, name: str, arr):
    np.ascontiguousarray(arr, dtype=np.float32).tofile(io / f"in_{name}.bin")


def read_out(io: Path, tag: str, name: str, shape):
    return np.fromfile(io / f"{tag}_{name}.bin", dtype=np.float32).reshape(shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--text", type=Path, required=True)
    ap.add_argument("--io", type=Path, required=True)
    ap.add_argument("--mode", choices=["isolated", "chain"], default="isolated")
    ap.add_argument("--units", default="ane")
    ap.add_argument("--stages", default="")
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--suffix", default="", help="model name suffix (variants)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    io = args.io; io.mkdir(parents=True, exist_ok=True)
    R = lambda k: np.load(args.ref / f"s{args.step}_{k}.npy")
    meta = json.loads((args.ref / "meta.json").read_text())
    txt = np.load(args.text)
    stages = [s for s in args.stages.split(",") if s] or ["cond"] + [str(i) for i in range(25)]
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    temb = R("temb")
    cur_img = cur_txt = None
    tag = args.units
    for st in stages:
        key = f"{args.mode}/{args.units}/step{args.step}/{st}{args.suffix}"
        if st == "cond":
            model = args.models / f"{PFX}Conditioning{args.suffix}.mlmodelc"
            per = {}
            for s, ts in enumerate(meta["timesteps"]):
                if not (args.ref / f"s{s}_temb.npy").exists():
                    continue
                write_in(io, "pooled_text_embeddings", txt["pooled"])
                write_in(io, "timestep", np.array([ts], np.float32))
                info = run_probe(model, io, tag, args.units, args.n)
                if "error" not in info:
                    info.update(stats(read_out(io, tag, "modulation_inputs", (1, 1536)), np.load(args.ref / f"s{s}_temb.npy")))
                per[f"t{ts:g}"] = info
            results[key] = per
            print(key, json.dumps(per), flush=True)
            continue
        k = int(st)
        model = args.models / f"{PFX}Stage{k}{args.suffix}.mlmodelc"
        if k == 0:
            write_in(io, "latent_image_embeddings", R("latent_in"))
            write_in(io, "token_level_text_embeddings", txt["hidden"])
            write_in(io, "modulation_inputs", temb)
            refs = {"latent_image_embeddings_out": R("b0_in_img"), "token_level_text_embeddings_out": R("b0_in_txt")}
        else:
            if args.mode == "chain" and cur_img is not None:
                img, tx = cur_img, cur_txt
            else:
                img, tx = R(f"b{k-1}_in_img"), R(f"b{k-1}_in_txt")
            write_in(io, "latent_image_embeddings", img)
            write_in(io, "token_level_text_embeddings", tx)
            write_in(io, "modulation_inputs", temb)
            if k == 24:
                refs = {"noise_pred": R("noise_pred")}
            else:
                refs = {"latent_image_embeddings_out": R(f"b{k-1}_out_img"),
                        "token_level_text_embeddings_out": R(f"b{k-1}_out_txt")}
        info = run_probe(model, io, tag, args.units, args.n)
        if "error" not in info:
            outs = {n: read_out(io, tag, n, r.shape) for n, r in refs.items()}
            for n, r in refs.items():
                info[n] = stats(outs[n], r)
            if "latent_image_embeddings_out" in outs:
                cur_img, cur_txt = outs["latent_image_embeddings_out"], outs["token_level_text_embeddings_out"]
        results[key] = info
        print(key, json.dumps(info), flush=True)
        args.out.write_text(json.dumps(results, indent=1))
    args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
