#!/usr/bin/env python3
"""HTTP Range helpers for streaming tensors out of remote .safetensors files (no full download).

Plain HTTPS with a generic User-Agent; no token, cookie or account data is ever sent (urllib does not
read HF_TOKEN / netrc). Every range read is retried with backoff and its byte count verified. Each
read is appended to results/wan22_mac/logs/fetch_ledger.jsonl (url path, bytes, seconds) so totals
can be computed afterwards.

Library only:
  from wan22_http import url_of, header, fetch_tensors, get_range
"""
import json, os, struct, time, urllib.error, urllib.request
from pathlib import Path

import numpy as np
import torch

REPO = "https://huggingface.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers/resolve/main/"
UA = {"User-Agent": "python-urllib/3 safetensors-range-reader"}
RES = Path(__file__).resolve().parent.parent / "results" / "wan22_mac"
LEDGER = RES / "logs" / "fetch_ledger.jsonl"
for _k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
    os.environ.pop(_k, None)

TDT = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}


def url_of(path):
    return REPO + path


def _ledger(path, nbytes, secs, kind):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps(dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), file=path.replace(REPO, ""),
                                bytes=nbytes, s=round(secs, 3), kind=kind)) + "\n")


def get_range(url, start, end, kind="range", tries=6):
    """Bytes [start, end] inclusive; retried with exponential backoff, length verified."""
    want = end - start + 1
    err = None
    for i in range(tries):
        t0 = time.time()
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=180) as r:
                if r.status != 206:
                    raise IOError(f"HTTP status {r.status} (range not honoured?)")
                data = r.read()
            if len(data) != want:
                raise IOError(f"short read {len(data)} vs {want}")
            _ledger(url, want, time.time() - t0, kind)
            return data
        except (urllib.error.URLError, IOError, OSError, TimeoutError) as e:  # noqa: PERF203
            if isinstance(e, urllib.error.HTTPError) and 400 <= e.code < 500 and e.code != 429:
                raise   # client error (wrong path etc.): retrying does not help
            err = e
            w = min(60, 2 ** i * 2)
            print(f"  [http] retry {i + 1}/{tries} after {w}s: {e}", flush=True)
            time.sleep(w)
    raise IOError(f"range fetch failed after {tries} tries: {err}")


def get_whole(path, tries=6):
    """Small whole file (configs / tokenizer), verified against Content-Length."""
    url = url_of(path)
    err = None
    for i in range(tries):
        t0 = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180) as r:
                n = r.headers.get("Content-Length")
                data = r.read()
            if n is not None and int(n) != len(data):
                raise IOError(f"short read {len(data)} vs {n}")
            _ledger(url, len(data), time.time() - t0, "whole")
            return data
        except (urllib.error.URLError, IOError, OSError, TimeoutError) as e:  # noqa: PERF203
            if isinstance(e, urllib.error.HTTPError) and 400 <= e.code < 500 and e.code != 429:
                raise   # client error (wrong path etc.): retrying does not help
            err = e
            w = min(60, 2 ** i * 2)
            print(f"  [http] retry {i + 1}/{tries} after {w}s: {e}", flush=True)
            time.sleep(w)
    raise IOError(f"fetch failed after {tries} tries: {err}")


_HDR = {}


def header(path):
    """(header dict without __metadata__, data base offset, metadata)."""
    if path not in _HDR:
        url = url_of(path)
        n = struct.unpack("<Q", get_range(url, 0, 7, "header"))[0]
        assert 0 < n < 100_000_000, n
        h = json.loads(get_range(url, 8, 8 + n - 1, "header"))
        meta = h.pop("__metadata__", None)
        _HDR[path] = (h, 8 + n, meta)
    return _HDR[path]


def to_tensor(raw, info):
    t = torch.frombuffer(bytearray(raw), dtype=TDT[info["dtype"]])
    return t.reshape(info["shape"])


def fetch_tensors(path, names, step=64 << 20, verbose=True):
    """Fetch the named tensors (original dtype) from a remote safetensors file.
    Contiguous runs are fetched as one span in <=64 MB pieces. Returns (dict, bytes, seconds)."""
    h, base, _ = header(path)
    url = url_of(path)
    spans = sorted((h[k]["data_offsets"][0], h[k]["data_offsets"][1], k) for k in names)
    groups, cur = [], []
    for s, e, k in spans:   # merge spans separated by < 1 MB of unrelated data
        if cur and s - cur[-1][1] > (1 << 20):
            groups.append(cur)
            cur = []
        cur.append((s, e, k))
    if cur:
        groups.append(cur)
    out, tot, t0 = {}, 0, time.time()
    for g in groups:
        lo, hi = g[0][0], max(e for _, e, _ in g)
        buf = bytearray()
        for s in range(lo, hi, step):
            buf += get_range(url, base + s, base + min(hi, s + step) - 1)
        tot += hi - lo
        for s, e, k in g:
            out[k] = to_tensor(buf[s - lo:e - lo], h[k])
        del buf
    dt = time.time() - t0
    if verbose:
        print(f"  [http] {len(names)} tensors, {tot / 1e6:.1f} MB in {dt:.1f}s ({tot / 1e6 / max(dt, 1e-3):.1f} MB/s)",
              flush=True)
    return out, tot, dt


def fetch_rows(path, name, rows):
    """Selected rows of a 2-D tensor (e.g. an embedding table) -> {row: tensor[dim]}."""
    h, base, _ = header(path)
    info = h[name]
    s0 = info["data_offsets"][0]
    ncol = info["shape"][1]
    es = {"F32": 4, "F16": 2, "BF16": 2}[info["dtype"]]
    url = url_of(path)
    out = {}
    for r in sorted(set(int(x) for x in rows)):
        a = base + s0 + r * ncol * es
        out[r] = to_tensor(get_range(url, a, a + ncol * es - 1, "rows"), dict(dtype=info["dtype"], shape=[ncol]))
    return out


def np_from(t):
    return t.float().numpy() if t.dtype == torch.bfloat16 else t.numpy()
