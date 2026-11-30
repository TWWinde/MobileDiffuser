#!/usr/bin/env python3
"""Phase 4 / B2: rebuild already converted layers with the 'update' output (fp32 residual kept by the runner),
from their q8 files and knobs only (no network, no raw weights); re-run the teacher-forced ANE gates; replace the
installed T5LayerNN.mlmodelc only if all gates pass. The previous ANE results are kept as ane_hidden_output.json.

  t5_rebuild_update.py --layers 0,1,2,3,4,5
"""
import argparse, json, shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_common as C  # noqa: E402
import t5_layers as TL  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--layers", required=True)
a = ap.parse_args()
for L in [int(x) for x in a.layers.split(",")]:
    d = TL.ldir(L)
    kn = json.loads((d / "knobs.json").read_text())
    if kn.get("output") == "update" and (C.STAGE / f"T5Layer{L:02d}.build.json").exists() and \
            json.loads((C.STAGE / f"T5Layer{L:02d}.build.json").read_text()).get("output") == "update":
        C.plog(f"B rebuild-update L{L:02d}: already done")
        continue
    kn["output"] = "update"
    (d / "knobs.json").write_text(json.dumps(kn, indent=1, default=float))
    if (d / "ane.json").exists() and not (d / "ane_hidden_output.json").exists():
        (d / "ane.json").rename(d / "ane_hidden_output.json")
    tmp = C.TMP / f"build_{L:02d}"
    if tmp.exists():
        shutil.rmtree(tmp)
    ok, out = TL.child(["build", "--layer", L], C.LOGS / f"B_build_L{L:02d}_update.log")
    if not ok:
        sys.exit(f"build L{L} failed: {out}")
    name = f"T5Layer{L:02d}"
    b = json.loads((tmp / f"{name}.build.json").read_text())
    assert b["all_int8_identical"] and b["all_scales_carry_s"] and b["vector_post_mul_for_rescaled"], b
    b["output"] = "update"
    (tmp / f"{name}.build.json").write_text(json.dumps(b, indent=1, default=str))
    ok, out = TL.child(["ane", "--layer", L, "--model", tmp / f"{name}.mlmodelc"], C.LOGS / f"B_ane_L{L:02d}_update.log")
    if not ok:
        sys.exit(f"ane L{L} failed: {out}")
    sims = json.loads((d / "sims.json").read_text()) if (d / "sims.json").exists() else {}
    g = TL.gates(L, sims, json.loads((d / "ane.json").read_text()))
    if not all(g.values()):
        sys.exit(f"L{L} gates failed {g}")
    shutil.rmtree(C.STAGE / f"{name}.mlmodelc")
    (C.STAGE / f"{name}.build.json").unlink()
    shutil.move(str(tmp / f"{name}.mlmodelc"), str(C.STAGE / f"{name}.mlmodelc"))
    shutil.move(str(tmp / f"{name}.build.json"), str(C.STAGE / f"{name}.build.json"))
    tmp.rmdir()
    st = json.loads((d / "status.json").read_text())
    st["gates"], st["output"] = g, "update"
    (d / "status.json").write_text(json.dumps(st, indent=1))
    C.plog(f"B rebuild-update L{L:02d}: installed, gates {g}")
