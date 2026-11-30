#!/usr/bin/env python3
"""Phase 4 / B3: umT5 final RMS norm as a Core ML stage T5Final.mlmodelc, and the encoder meta file.

  t5_final.py fetch      encoder.final_layer_norm.weight (8,192 bytes, shard 3; ONE read, guarded) -> phase4/final/
                         gain.npy (exact values, 4096 floats; part of the product); HF-chain reproduction check of
                         embeds/p0.npy, p1.npy; fp32 reference final embeddings of all prompts -> phase4/final/E_ref/
  t5_final.py build      T5Final (hidden [1,256,4096] = residual / R, row_mask [1,256,1] -> text_emb [1,256,4096],
                         true scale, pad rows zero; same max-normalised RMS formulation as the layers) -> STAGE,
                         teacher-forced ANE check on the HF layer-23 outputs, STAGE/t5_encoder.json
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_common as C  # noqa: E402
import t5_stage as T  # noqa: E402
import t5_layer0 as L0  # noqa: E402
import t5_layers as TL  # noqa: E402

FD = C.P4 / "final"
OFF = (1442922496, 1442930688)
EPS = 1e-6


def final_norm_ref(w, h):
    """encode_wan_prompts.final_norm (T5LayerNorm) in float64."""
    h = np.asarray(h, np.float64)
    return np.asarray(w, np.float64) * (h / np.sqrt((h * h).mean(-1, keepdims=True) + EPS))


def cmd_fetch(a):
    FD.mkdir(parents=True, exist_ok=True)
    if (FD / "gain.npy").exists() or (FD / "fetch_started").exists():
        sys.exit("final norm weight already fetched (or a fetch was started): not reading it again")
    (FD / "fetch_started").write_text(time.strftime("%F %T"))
    import wan22_http as H
    b = H.get_range(H.url_of(C.TE[2]), TL.BASES[3] + OFF[0], TL.BASES[3] + OFF[1] - 1, "range")
    w = (np.frombuffer(b, np.uint16).astype(np.uint32) << 16).view(np.float32).copy()
    np.save(FD / "gain.npy", w)
    rep = dict(bytes=len(b), min=float(w.min()), max=float(w.max()), fp16_exact=bool(np.array_equal(w.astype(np.float16).astype(np.float32), w)))
    P = L0.prompts()
    (FD / "E_ref").mkdir(exist_ok=True)
    for p in P:
        e = final_norm_ref(w, TL.ref_out(23, p["name"]))
        np.save(FD / "E_ref" / f"{p['name']}.npy", e.astype(np.float32))
    chk = {}
    for nm in ("p0", "p1"):
        e = np.load(FD / "E_ref" / f"{nm}.npy").astype(np.float64)
        old = np.load(C.RES / "embeds" / f"{nm}.npy").astype(np.float64)[:e.shape[0]]
        chk[nm] = dict(rel=C.rel(e, old), max_abs_diff=float(np.abs(e - old).max()), L=e.shape[0])
    rep["hf_chain_vs_embeds_npy"] = chk
    rep["ok_lt_1e-5"] = all(v["rel"] < 1e-5 for v in chk.values())
    (FD / "fetch.json").write_text(json.dumps(rep, indent=1))
    C.plog(f"B3 final norm weight: {json.dumps(rep)}")


def build_final(gain):
    import torch, torch.nn as nn
    torch.set_grad_enabled(False)

    class Final(nn.Module):
        def __init__(self):
            super().__init__()
            self.g = nn.Parameter(torch.from_numpy(gain.astype(np.float32)).reshape(1, 1, -1))
            self.sqrtD = math.sqrt(gain.shape[0])

        def forward(self, hidden, row_mask):
            m = hidden.abs().amax(-1, keepdim=True).clamp(min=T.TINY)
            y = hidden / m
            ss = (y * y).sum(-1, keepdim=True)
            c = (self.sqrtD * torch.rsqrt(ss + (1.0 - row_mask)) * row_mask) / m
            return (hidden * c) * self.g

    return Final().eval()


def cmd_build(a):
    import torch
    gain = np.load(FD / "gain.npy")
    P = L0.prompts()
    m = build_final(gain)
    # fp32 algebra check of the formulation vs the T5LayerNorm reference (padded, R = 1024)
    alg = []
    for p in P:
        h = TL.ref_out(23, p["name"])
        ins = T.stage_inputs(h, h.shape[0], TL.RVAL)
        o = m(torch.from_numpy(ins["hidden"]), torch.from_numpy(ins["row_mask"]))[0].numpy()
        e = np.load(FD / "E_ref" / f"{p['name']}.npy")
        alg.append(C.rel(o[:h.shape[0]], e))
        assert np.all(o[h.shape[0]:] == 0)
    out = C.TMP / "final"
    mc, info = C.convert_compile(m, [("hidden", (1, C.S, C.D)), ("row_mask", (1, C.S, 1))], ["text_emb"], "T5Final", out)
    work = C.TMP / "final_ane"
    cases = []
    for p in P:
        h = TL.ref_out(23, p["name"])
        ins = T.stage_inputs(h, h.shape[0], TL.RVAL)
        C.wbin(work / p["name"] / "in" / "hidden.bin", ins["hidden"])
        C.wbin(work / p["name"] / "in" / "row_mask.bin", ins["row_mask"])
        cases.append((work / p["name"] / "in", work / p["name"] / "out"))
    r = C.run_multi(mc, cases, C.LOGS / "B3_final_ane.log", repeat=10)
    res = dict(convert=info, runner={k: v for k, v in r.items()}, fp32_formulation_vs_ref_max_rel=float(max(alg)), per_prompt={})
    for p, (ind, outd) in zip(P, cases):
        o = C.rbin(outd / "text_emb.bin", (C.S, C.D)).astype(np.float64)
        Lp = len(p["ids"])
        e = np.load(FD / "E_ref" / f"{p['name']}.npy").astype(np.float64)
        cs = (o[:Lp] * e).sum(1) / (np.linalg.norm(o[:Lp], axis=1) * np.linalg.norm(e, axis=1))
        res["per_prompt"][p["name"]] = dict(rel=C.rel(o[:Lp], e), cos_min=float(cs.min()), pad_zero=bool(np.all(o[Lp:] == 0)),
                                            finite=bool(np.isfinite(o).all()))
    pp = res["per_prompt"]
    res["summary"] = dict(rel_max=max(v["rel"] for v in pp.values()), rel_median=float(np.median([v["rel"] for v in pp.values()])),
                          cos_min=min(v["cos_min"] for v in pp.values()), pad_zero_all=all(v["pad_zero"] for v in pp.values()),
                          finite_all=all(v["finite"] for v in pp.values()), devices=r.get("devices"), non_ane=r.get("non_ane"),
                          predict_ms=r["case_predict_ms"][0] if r["case_predict_ms"] else None)
    import shutil
    shutil.rmtree(work)
    if (C.STAGE / "T5Final.mlmodelc").exists():
        shutil.rmtree(C.STAGE / "T5Final.mlmodelc")
    shutil.move(str(mc), str(C.STAGE / "T5Final.mlmodelc"))
    out.rmdir()
    (FD / "final_stage.json").write_text(json.dumps(res, indent=1, default=str))
    meta = dict(model="umT5-XXL encoder of FastWan2.2-TI2V-5B-FullAttn-Diffusers as Core ML stages (phase 4)",
                layers=24, R=TL.RVAL, S=C.S, dim=C.D, stages=[f"T5Layer{i:02d}.mlmodelc" for i in range(24)] + ["T5Final.mlmodelc"],
                layer_io=dict(inputs=dict(hidden="[1,256,4096] residual / R (fp16)", key_bias="[1,1,1,256] 0 real / -1e4 pad",
                                          row_mask="[1,256,1] 1 real / 0 pad"),
                              output="update [1,256,4096] = this layer's (attention + FFN) update / R, pad rows zero; the caller "
                                     "keeps the residual in float32 (h += update) and feeds float16(h) to the next stage"),
                final_io=dict(inputs=dict(hidden="[1,256,4096] residual / R", row_mask="[1,256,1]"),
                              output="text_emb [1,256,4096] true scale, pad rows zero"),
                embedding="t5_embed.json (lookup on the CPU; encoder input hidden = e / R)",
                tokenisation="T5TokenizerFast(tokenizer/), tok([prompt], truncation=True, max_length=512, add_special_tokens=True), "
                             "no padding; L must be <= 255",
                knobs={f"T5Layer{i:02d}": {k: v for k, v in json.loads((TL.ldir(i) / "knobs.json").read_text()).items()
                                           if k in ("a1", "a2", "ao", "e", "rows_rescaled", "score_shift")} for i in range(24)},
                runner="wan_probe_run --t5 STAGE --token-ids ids.i32 --out DIR; --generate ... --token-ids ids.i32")
    (C.STAGE / "t5_encoder.json").write_text(json.dumps(meta, indent=1))
    C.plog(f"B3 T5Final: {json.dumps(res['summary'], default=str)}; fp32 formulation max rel {res['fp32_formulation_vs_ref_max_rel']:.2e}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("fetch")
    sp.add_parser("build")
    a = ap.parse_args()
    {"fetch": cmd_fetch, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
