#!/usr/bin/env python3
"""Fetch ONLY the tensors of one transformer block from a remote safetensors shard via HTTP
range requests (no full download), and save them as a small local safetensors file.

  python fetch_sd35_block_weights.py --url <resolve url of shard> --prefix transformer_blocks.0. \
      --out sd35m_probe/weights/block0.safetensors
"""
import argparse, json, struct, urllib.request
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

UA = {"User-Agent": "python-urllib/3 safetensors-range-fetch"}
DT = {"F32": np.float32, "F16": np.float16, "BF16": None}


def get_range(url, start, end):  # inclusive end
    req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    assert len(data) == end - start + 1, f"short read {len(data)} vs {end - start + 1} (range ignored?)"
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    n = struct.unpack("<Q", get_range(a.url, 0, 7))[0]
    assert 0 < n < 50_000_000, n
    header = json.loads(get_range(a.url, 8, 8 + n - 1))
    base = 8 + n
    names = sorted(k for k in header if k.startswith(a.prefix))
    print(f"header {n} B, {len(header)} entries, {len(names)} match {a.prefix!r}")
    spans = [(header[k]["data_offsets"][0], header[k]["data_offsets"][1]) for k in names]
    lo, hi = min(s for s, _ in spans), max(e for _, e in spans)
    tot = sum(e - s for s, e in spans)
    print(f"block bytes {tot/1e6:.1f} MB, contiguous span {(hi-lo)/1e6:.1f} MB")
    # fetch the contiguous span in pieces if it is not much larger than the tensors themselves
    out = {}
    if hi - lo <= 1.2 * tot:
        buf = bytearray()
        step = 64 << 20
        for s in range(lo, hi, step):
            buf += get_range(a.url, base + s, base + min(hi, s + step) - 1)
            print(f"  fetched {len(buf)/1e6:.0f}/{(hi-lo)/1e6:.0f} MB", flush=True)
        get = lambda s, e: bytes(buf[s - lo:e - lo])
    else:
        get = lambda s, e: get_range(a.url, base + s, base + e - 1)
    for k, (s, e) in zip(names, spans):
        info = header[k]
        assert info["dtype"] in ("F32", "F16"), info["dtype"]
        arr = np.frombuffer(get(s, e), dtype=DT[info["dtype"]]).reshape(info["shape"])
        out[k] = torch.from_numpy(arr.copy())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(a.out))
    print(f"saved {len(out)} tensors -> {a.out}")
    for k in names:
        print(f"  {k} {header[k]['dtype']} {header[k]['shape']}")


if __name__ == "__main__":
    main()
