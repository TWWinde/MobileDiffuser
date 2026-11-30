#!/usr/bin/env python3
"""Phase 4 / B6: collect Part B results from the raw result files -> phase4/partB_summary.json (no computation)."""
import json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_common as C  # noqa: E402

P4 = C.P4
G = ("cal", "test", "p01")


def j(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def ts(s):
    return time.mktime(time.strptime(s, "%Y-%m-%d %H:%M:%S"))


ledger = [json.loads(l) for l in (C.RES / "logs" / "fetch_ledger.jsonl").read_text().splitlines()]
partB = ledger[521 + 38:]
rows = []
for L in range(24):
    d = P4 / "layers" / f"{L:02d}"
    st, kn, sims, ane = j(d / "status.json") or {}, j(d / "knobs.json"), j(d / "sims.json") or {}, j(d / "ane.json")
    stats = j(d / "stats.json")
    build = j(C.STAGE / f"T5Layer{L:02d}.build.json")
    win = [e for e in st.get("log", []) if "fetch_started" in e[1]]
    sv = [e for e in st.get("log", []) if "saved" in e[1]]
    fetched = None
    if win and sv:
        t0, t1 = ts(win[0][0]), ts(sv[0][0])
        ent = [e for e in partB if t0 <= ts(e["t"]) <= t1]
        fetched = dict(reads=len(ent), bytes=sum(e["bytes"] for e in ent), files=sorted({e["file"].split("/")[-1] for e in ent}))
    r = dict(layer=L, fetched=fetched, check_p0_p1_maxabs=st.get("check_p0_p1_maxabs"))
    if kn:
        r["knobs"] = {k: kn[k] for k in ("a1", "a2", "ao", "e", "score_shift", "rows_rescaled", "raised", "notes")}
        rg = kn.get("range", {})
        r["range"] = dict(max_q=rg.get("max_q"), max_k=rg.get("max_k"), max_v=rg.get("max_v"), max_u0=rg.get("max_u0"),
                          max_u1=rg.get("max_u1"), max_f=rg.get("max_f"), max_score=rg.get("max_score"),
                          min_fp16_headroom_intermediates=rg.get("min_fp16_headroom_intermediates"),
                          raw_out_max=rg.get("raw_linear_out_max"), raw_out_headroom=rg.get("raw_linear_out_headroom_vs_65504"),
                          acc_headroom=rg.get("accumulator_headroom_vs_2p21"))
    if stats:
        r["stats"] = {k: stats.get(k) for k in ("max_out", "max_o", "max_d", "max_score", "min_score", "max_f", "where", "source")}
    if sims.get("G1"):
        r["G1_e_upd_all"] = {g: sims["G1"][g]["e_upd_all"] for g in G}
    elif L == 0:
        r["G1_e_upd_all"] = {g: v["e_upd_all"] for g, v in j(P4 / "layer00" / "hold_report.json")["G1_algebra_raw_fp32"].items() if g in G}
    simk = sims.get("sim_int8") or sims.get("sim_int8_knobs_vs_hf")
    if simk:
        r["sim_int8"] = {g: [simk[g]["e_upd_all"], simk[g]["e_upd_normal"]] for g in G}
    if ane:
        r["G2"] = {g: [ane["G2_ane_vs_fp32_same_int8"][g]["e_upd_all"], ane["G2_ane_vs_fp32_same_int8"][g]["e_upd_normal"]] for g in G}
        r["G3"] = {g: [ane["G3_ane_vs_hf"][g]["e_upd_all"], ane["G3_ane_vs_hf"][g]["e_upd_normal"],
                       ane["G3_ane_vs_hf"][g]["cos_tok_min"]] for g in G}
        r["G4"] = {k: ane["G4"][k] for k in ("all_finite", "pad_rows_exactly_zero", "max_abs_out_scaled", "placement")}
        r["timing"] = ane["timing"]
        if max(v[0] for v in r["G2"].values()) > 0.005:
            r["token_split"] = ane.get("token_split")
    if build:
        r["build"] = dict(total_s=build.get("total_s"), mlmodelc_mb=build.get("mlmodelc_mb"),
                          int8_identical=build.get("all_int8_identical"), scales_carry_s=build.get("all_scales_carry_s"),
                          vector_post_mul=build.get("vector_post_mul_for_rescaled"))
    r["gates"] = st.get("gates")
    r["done"] = st.get("done")
    rows.append(r)
S = dict(layers=rows,
         final=j(P4 / "final" / "final_stage.json") and j(P4 / "final" / "final_stage.json")["summary"],
         final_fetch=j(P4 / "final" / "fetch.json"),
         e2e=dict(free=j(P4 / "e2e" / "free.json"), regress=j(P4 / "e2e" / "regress.json"), step1=j(P4 / "e2e" / "step1.json"),
                  gen=j(P4 / "e2e" / "gen.json"), twice=j(P4 / "e2e" / "twice.json")),
         fetch_partB=dict(reads=len(partB), bytes=sum(e["bytes"] for e in partB), files=sorted({e["file"] for e in partB}),
                          retries_or_errors=None),
         disk_free_gb=C.free_gb())
if S["e2e"]["free"]:
    S["e2e"]["free"] = {k: v for k, v in S["e2e"]["free"].items() if k != "first_pass_timing"} | \
        dict(first_pass_timing_summary={k: {kk: vv for kk, vv in v.items() if kk != "per_layer"} for k, v in S["e2e"]["free"]["first_pass_timing"].items()},
             first_run_per_layer=S["e2e"]["free"]["first_pass_timing"][next(iter(S["e2e"]["free"]["first_pass_timing"]))]["per_layer"])
(P4 / "partB_summary.json").write_text(json.dumps(S, indent=1, ensure_ascii=False, default=str))
print(json.dumps(S["fetch_partB"]), S["disk_free_gb"])
