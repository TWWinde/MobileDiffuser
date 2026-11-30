#!/usr/bin/env python3
"""Compare raw float32 output dumps in an io dir: ane vs cpu (Core ML) and cpu vs torch fp32."""
import sys
from pathlib import Path

import numpy as np

io = Path(sys.argv[1])
pairs = [("ane", "cpu"), ("cpu", "torch"), ("ane", "torch")]
for name in ["latent_image_embeddings_out", "token_level_text_embeddings_out"]:
    arrs = {t: np.fromfile(io / f"{t}_{name}.bin", dtype=np.float32) for t in ["ane", "cpu", "torch"]
            if (io / f"{t}_{name}.bin").exists()}
    for t, a in arrs.items():
        print(f"{name} {t}: n={a.size} nan={int(np.isnan(a).sum())} inf={int(np.isinf(a).sum())} absmax={np.nanmax(np.abs(a)):.4g}")
    for a, b in pairs:
        if a in arrs and b in arrs:
            x, y = arrs[a].astype(np.float64), arrs[b].astype(np.float64)
            ok = np.isfinite(x) & np.isfinite(y)
            rel = np.linalg.norm(x[ok] - y[ok]) / np.linalg.norm(y[ok])
            print(f"{name} {a}-vs-{b}: relL2={rel:.3e} maxabs={np.abs(x[ok]-y[ok]).max():.4g} (finite {ok.mean()*100:.2f}%)")
