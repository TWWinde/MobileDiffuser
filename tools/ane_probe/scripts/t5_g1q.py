#!/usr/bin/env python3
"""Phase 4: algebra check of the scaled graph without raw weights (substitute for G1 where the raw weights were lost):
HF UMT5Block strictly loaded with the dequantised q8 weights vs the scaled stage graph with the same weights (fp32),
same prompts and inputs (the HF reference inputs). Writes layers/NN/g1q.json.
  t5_g1q.py --layers 13
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_common as C, t5_layer0 as L0, t5_layers as TL, t5_stage as T  # noqa: E401,E402

ap = argparse.ArgumentParser(); ap.add_argument("--layers", required=True); a = ap.parse_args()
import torch
torch.set_grad_enabled(False)
cfg, P = T.hf_config(), L0.prompts()
for L in [int(x) for x in a.layers.split(",")]:
    sd, _ = L0.load_q8(TL.q8_path(L))
    kn = json.loads((TL.ldir(L) / "knobs.json").read_text()); spec = TL.knobs_to_spec(kn)
    h_in = [TL.ref_in(L, p["name"]).astype(np.float32) for p in P]
    blk = T.hf_block(cfg, {k: v.clone() for k, v in sd.items()})
    hf_q = [TL.hf_forward(blk, h).astype(np.float64) for h in h_in]
    del blk
    g = TL.metrics(P, h_in, hf_q, TL.sim_stage(cfg, sd, spec, h_in))
    (TL.ldir(L) / "g1q.json").write_text(json.dumps(dict(note="HF block with dequantised q8 weights vs scaled graph with the same weights (fp32)", metrics=g), indent=1))
    C.plog(f"B G1q L{L:02d}: { {k: g[k]['e_upd_all'] for k in g} }")
