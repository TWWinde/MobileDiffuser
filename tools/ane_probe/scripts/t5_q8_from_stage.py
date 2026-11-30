#!/usr/bin/env python3
"""Phase 4: reconstruct a layer's q8 content from its installed compiled stage (STAGE/T5LayerNN.mlmodelc) and verify it
against phase4/q8/layerNN.npz; optionally write the reconstruction and delete the original (disk pressure).

The compiled stage holds, in weights/weight.bin: the int8 data of the 7 linears (identical to the q8 file, verified at
build), their fp16 row scales (= q8 scale x s_i, rounded to fp16), the two norm gains (fp16, x c / 2^a) and the full
position-bias tensor [1,64,256,256] (fp16), from which the 32 x 64 relative-attention-bias table is read back through
the HF bucket map. A rebuild from the reconstruction differs from a rebuild from the original only by the fp16
rounding of the row scales (<= 2^-11 relative), i.e. it reproduces the installed stage.

  t5_q8_from_stage.py verify --layers 0,1,...            -> layers/NN/q8_from_stage.json
  t5_q8_from_stage.py replace --layers ...               verify; if exact, delete q8/layerNN.npz (disk pressure)
  t5_q8_from_stage.py restore --layers ...               write q8/layerNN.npz again from the installed stage
"""
import argparse, json, re, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_common as C  # noqa: E402
import t5_layers as TL  # noqa: E402
import t5_stage as T  # noqa: E402


def blob(mc, offset, dtype):
    import struct
    with open(Path(mc) / "weights" / "weight.bin", "rb") as f:
        f.seek(offset)
        sentinel, dt, size, off = struct.unpack("<IIQQ", f.read(24))
        assert sentinel == 0xDEADBEEF
        f.seek(off)
        return np.frombuffer(f.read(size), dtype)


def const_offset(mil, name):
    m = re.search(rf"{re.escape(name)} = const\(\)\[name = string\(\"{re.escape(name)}\"\), val = tensor<fp16, \[([\d, ]+)\]>"
                  rf"\(BLOBFILE\(path = string\(\"@model_path/weights/weight.bin\"\), offset = uint64\((\d+)\)", mil)
    return [int(x) for x in m.group(1).split(",")], int(m.group(2))


def reconstruct(L):
    mc = C.STAGE / f"T5Layer{L:02d}.mlmodelc"
    mil = (mc / "model.mil").read_text()
    kn = json.loads((TL.ldir(L) / "knobs.json").read_text())
    spec = TL.knobs_to_spec(kn)
    out = {}
    for k in TL.GROUP_OF:
        m = re.search(rf"w_{k}_to_fp16_quantized = constexpr_blockwise_shift_scale\(data = tensor<int8, \[(\d+), (\d+)\]>\(BLOBFILE\("
                      rf"path = string\(\"@model_path/weights/weight.bin\"\), offset = uint64\((\d+)\)\)\), scale = tensor<fp16, "
                      rf"\[(\d+), 1\]>\(BLOBFILE\(path = string\(\"@model_path/weights/weight.bin\"\), offset = uint64\((\d+)\)", mil)
        o, i = int(m.group(1)), int(m.group(2))
        out[f"{k}_q"] = blob(mc, int(m.group(3)), np.int8).reshape(o, i).copy()
        s_i = spec["rowscale"].get(k, np.ones(o, np.float32)).astype(np.float64)
        out[f"{k}_s"] = (blob(mc, int(m.group(5)), np.float16).astype(np.float64) / s_i).astype(np.float32)
    a1, a2 = 2.0 ** kn["a1"], 2.0 ** kn["a2"]
    for g, a in (("g1", a1), ("g2", a2)):
        shp, off = const_offset(mil, f"{g}_to_fp16")
        out[g] = (blob(mc, off, np.float16).astype(np.float64) * a).astype(np.float16)
    shp, off = const_offset(mil, "pb_to_fp16")
    pb = blob(mc, off, np.float16).reshape(shp)[0]                       # [64,256,256]
    from transformers.models.umt5.modeling_umt5 import UMT5Attention
    import torch
    att = UMT5Attention(T.hf_config(), has_relative_attention_bias=True)
    pos = torch.arange(C.S)
    buckets = att._relative_position_bucket(pos[None, :] - pos[:, None]).numpy()
    table = np.zeros((32, 64), np.float16)
    seen = np.zeros(32, bool)
    for b in range(32):
        ij = np.argwhere(buckets == b)
        if len(ij):
            i, j = ij[0]
            table[b] = pb[:, i, j]
            seen[b] = True
            assert np.all(pb[:, ij[:, 0], ij[:, 1]] == table[b][:, None]), f"bucket {b} not constant"
    out["rel_bias"] = table
    return out, seen


def verify(L):
    rec, seen = reconstruct(L)
    z = np.load(TL.q8_path(L))
    r = {}
    for k in TL.GROUP_OF:
        r[f"{k}_int8_identical"] = bool(np.array_equal(rec[f"{k}_q"], z[f"{k}_q"]))
        r[f"{k}_scale_max_rel"] = float(np.abs(rec[f"{k}_s"].astype(np.float64) / z[f"{k}_s"] - 1).max())
    for g in ("g1", "g2"):
        r[f"{g}_identical"] = bool(np.array_equal(rec[g], z[g]))
    used = seen
    r["rel_bias_buckets_seen"] = int(used.sum())
    r["rel_bias_identical_on_seen"] = bool(np.array_equal(rec["rel_bias"][used], z["rel_bias"][used]))
    r["exact"] = all(r[f"{k}_int8_identical"] for k in TL.GROUP_OF) and all(r[f"{k}_scale_max_rel"] < 2.0 ** -10 for k in TL.GROUP_OF) \
        and r["g1_identical"] and r["g2_identical"] and r["rel_bias_identical_on_seen"]
    return r, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["verify", "replace", "restore"])
    ap.add_argument("--layers", required=True)
    a = ap.parse_args()
    for L in [int(x) for x in a.layers.split(",")]:
        if a.cmd == "restore":
            restore(L)
            C.plog(f"B q8 L{L:02d}: restored from the installed stage")
            continue
        r, rec = verify(L)
        (TL.ldir(L) / "q8_from_stage.json").write_text(json.dumps(r, indent=1))
        C.plog(f"B q8-from-stage L{L:02d}: exact {r['exact']} (scale max rel {max(r[f'{k}_scale_max_rel'] for k in TL.GROUP_OF):.2e}, "
               f"buckets {r['rel_bias_buckets_seen']}/32)")
        if a.cmd == "replace" and r["exact"]:
            TL.q8_path(L).unlink()
            C.plog(f"B q8 L{L:02d}: q8 file deleted after an exact check; restore with t5_q8_from_stage.py restore --layers {L}")


def restore(L):
    rec, seen = reconstruct(L)
    kn = json.loads((TL.ldir(L) / "knobs.json").read_text())
    np.savez(TL.q8_path(L), **rec, spec=json.dumps(dict(R_in=kn["R_in"], R=kn["R"], prefolded=True)),
             note=f"restored from the installed T5Layer{L:02d}.mlmodelc (row scales fp16-rounded)")

if __name__ == "__main__":
    main()
