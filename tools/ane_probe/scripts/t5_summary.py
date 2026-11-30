#!/usr/bin/env python3
"""Phase 4: collect Part A results from the raw result files -> phase4/partA_summary.json (no computation)."""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_common as C  # noqa: E402

P4 = C.P4
j = lambda p: json.loads((P4 / p).read_text())  # noqa: E731
lin, elem, gelu, rms, attn = (j(f"probes/{n}.json") for n in ("lin", "elem", "gelu", "rms", "attn"))
dry, hold, ane, pad = j("dryrun.json"), j("layer00/hold_report.json"), j("layer00/ane_l0_stage.json"), j("layer00/padcheck.json")
emb = j("embed/schemes.json")
ledger = [json.loads(l) for l in (C.RES / "logs" / "fetch_ledger.jsonl").read_text().splitlines()[521:]]
S = dict(
    probes=dict(
        int8_linear_x1_vs_x64_weights_bitwise_identical=lin["int8_data_identical_x1_x64"],
        int8_linear_rel_err_vs_exact_int8_by_input_scale={k: v["rel_l2"] for k, v in lin["precision_int8"]["p1"].items() if isinstance(v, dict) and "rel_l2" in v},
        linear_overflow_first_bad_const_row0=lin["first_bad"]["row0_const"],
        linear_overflow_int_bound_at_last_good_and_first_bad=[lin["row0_int_partial_bound"][16], lin["row0_int_partial_bound"][17]],
        linear_overflow_then_scale=lin["overflow_then_scale"],
        activation_overflow=elem["overflow_mul"], exp=elem["exp"], subnormal_roundtrip=elem["subnormal_roundtrip"],
        gelu={k: dict(overall_max_abs=v["overall_max_abs"], max_abs_le1=v["|x|<=1"]["max_abs"]) for k, v in gelu.items() if k.startswith("g_")},
        rms={k: {kk: vv["rel_l2"] for kk, vv in rms[k].items()} for k in ("n", "n2", "n3")},
        attn_per_head=attn["per_head"]),
    dryrun=dict(convert=dry["convert"], ane_vs_cpu_rel=dry.get("ane_vs_cpu_rel"),
                **{u: {k: dry[u].get(k) for k in ("first_load_s", "case_predict_ms", "devices", "non_ane", "final_peak_rss_mb")} for u in ("ane", "cpu", "gpu")}),
    embedding=dict(chosen=emb["chosen_final"], reason=emb["chosen_reason"], gauss_floor=emb["gauss_floor_rowabs_int8"],
                   schemes={k: {kk: v.get(kk) for kk in ("median", "p99", "p999", "max", "bytes", "frac_rows_over_1p5x_floor")} for k, v in emb["schemes"].items()},
                   worst_rows_A=emb["worst_rows_analysis"]["worst_A"][:10], stats=emb["stats"],
                   verify=j("embed/verify_file.json"), file_json=json.loads((C.STAGE / "t5_embed.json").read_text())),
    layer0=dict(hf_reference=hold["hf_reference"]["check_p0_p1"], stats=hold["stats"], G1=hold["G1_algebra_raw_fp32"],
                sim_int8=hold["sim_int8_fakequant_vs_hf"], sim_table=hold.get("sim_table_error_hf_on_q8_rows"),
                sim_bf16=hold.get("sim_bf16_torch_cpu_estimate"), quant_per_linear=hold["quant_per_linear_cal"],
                equalisation=hold["equalisation_search_cal"], q8=hold["q8_chosen"],
                G2=ane["G2_ane_vs_fp32_same_int8"], G3=ane["G3_ane_vs_hf"], G4=ane["G4"], timing=ane["timing"], padcheck=pad,
                build=json.loads((C.STAGE / "T5Layer00.build.json").read_text())),
    fetch=dict(n_reads=len(ledger), bytes_total=sum(x["bytes"] for x in ledger),
               by_kind={k: sum(x["bytes"] for x in ledger if x["kind"] == k) for k in {x["kind"] for x in ledger}},
               files=sorted({x["file"] for x in ledger}), first=ledger[0]["t"] if ledger else None, last=ledger[-1]["t"] if ledger else None),
    disk_free_gb=C.free_gb())
(P4 / "partA_summary.json").write_text(json.dumps(S, indent=1, ensure_ascii=False, default=str))
print(json.dumps(S["fetch"]), S["disk_free_gb"])
