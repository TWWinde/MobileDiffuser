#!/usr/bin/env python3
"""Decode an SD3 latent [1,16,H,W] with a compiled Core ML VAEDecoder exactly like the Swift Decoder:
z/1.5305 + 0.0609; latents larger than the decoder input are decoded as overlapping tiles
(tileStarts / featherWeight port) and feather-blended; image = clamp((x+1)/2) -> uint8.
Each tile runs in a separate run_io_probe process (one model resident).

Usage: decode_sd3_latent_coreml.py <VAEDecoder.mlmodelc> <latent.npy> <out.png> <io_dir> [units]
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROBE = Path(__file__).resolve().parent.parent / "sd35m_probe/bin/run_io_probe"


def tile_starts(length, tile):
    if length <= tile:
        return [0]
    count = math.ceil((length - tile) / (tile // 2)) + 1
    return [int(round(i * (length - tile) / (count - 1))) for i in range(count)]


def feather(size, ramp, low, high):
    x = np.arange(size, dtype=np.float32)
    w = np.ones(size, np.float32)
    if low:
        w = np.minimum(w, (x + 0.5) / ramp)
    if high:
        w = np.minimum(w, (size - 1 - x + 0.5) / ramp)
    return np.maximum(w, 1e-4)


def main():
    vae, lat, out, io = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    units = sys.argv[5] if len(sys.argv) > 5 else "ane"
    io.mkdir(parents=True, exist_ok=True)
    meta = json.loads((vae / "metadata.json").read_text())[0]
    shp = json.loads(meta["inputSchema"][0]["shape"]) if isinstance(meta["inputSchema"][0]["shape"], str) \
        else meta["inputSchema"][0]["shape"]
    th, tw = int(shp[2]), int(shp[3])
    in_name = meta["inputSchema"][0]["name"]
    out_name = meta["outputSchema"][0]["name"]
    z = np.load(lat).astype(np.float32)
    _, C, H, W = z.shape
    ys, xs = tile_starts(H, th), tile_starts(W, tw)
    acc = wsum = None
    t0 = time.time()
    for iy, y0 in enumerate(ys):
        for ix, x0 in enumerate(xs):
            tile = z[:, :, y0:y0 + th, x0:x0 + tw] / 1.5305 + 0.0609
            np.ascontiguousarray(tile, np.float32).tofile(io / f"in_{in_name}.bin")
            r = subprocess.run([str(PROBE), str(vae), str(io), "vae", "1"], env=dict(os.environ, UNITS=units),
                               capture_output=True, text=True)
            if "ERROR" in r.stdout or r.returncode:
                raise RuntimeError(r.stdout + r.stderr)
            pix = np.fromfile(io / f"vae_{out_name}.bin", np.float32)
            s = int(round(math.sqrt(pix.size / 3 / (th * tw))))
            ph, pw = th * s, tw * s
            pix = pix.reshape(3, ph, pw)
            if acc is None:
                acc = np.zeros((3, H * s, W * s), np.float32); wsum = np.zeros((H * s, W * s), np.float32)
            ry = (th - (ys[1] - ys[0]) if len(ys) > 1 else 1) * s
            rx = (tw - (xs[1] - xs[0]) if len(xs) > 1 else 1) * s
            w = feather(ph, max(ry, 1), iy > 0, iy < len(ys) - 1)[:, None] * \
                feather(pw, max(rx, 1), ix > 0, ix < len(xs) - 1)[None, :]
            acc[:, y0 * s:y0 * s + ph, x0 * s:x0 * s + pw] += w * pix
            wsum[y0 * s:y0 * s + ph, x0 * s:x0 * s + pw] += w
    img = acc / wsum
    u8 = (np.clip((img + 1) * 0.5, 0, 1) * 255 + 0.5).astype(np.uint8).transpose(1, 2, 0)
    Image.fromarray(u8).save(out)
    print(f"[decode] {len(ys) * len(xs)} tiles -> {out} {u8.shape} {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
