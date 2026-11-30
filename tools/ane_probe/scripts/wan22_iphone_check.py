#!/usr/bin/env python3
"""Compare outputs pulled back from the iPhone (ANEProbe --wan ..., see ANEProbe/WanMode.swift and
run_wan_on_device.sh) with the Mac's Neural Engine outputs and with the fp32 references.

  wan22_iphone_check.py pull REMOTE [LOCAL]   copy every file below Documents/REMOTE on the phone to LOCAL
                                              (default results/wan22_iphone/phone/<REMOTE without a leading out/>)
  wan22_iphone_check.py block0     results/wan22_iphone/phone/block0/hidden_out.bin  vs  the Mac ANE output of the same
                                   inputs (results/wan22_iphone/mac/block0) and torch fp32 (phase1b/block0/ref_fp32.bin)
  wan22_iphone_check.py t5 --tags p0,p1,fox,egret [--run-prefix t5_]
                                   phone/<prefix><tag>/text_emb.bin (+ dump/hidden_after_NN.bin) vs mac/t5_<tag>/ and,
                                   where one exists, the fp32 reference embedding (phase4/final/E_ref)
  wan22_iphone_check.py gen --tag p0 --run gen_p0
                                   phone/<run>/x0_*.bin (+ frames_u8.rgb) vs the Mac run from text
                                   (wan22_mac/phase4/gen/t5_<tag>, frames from mac/dec_<tag>), timing summary
  wan22_iphone_check.py media --run gen_p0 --name iphone_p0     mp4 + contact sheet from the phone's frames
  BUNDLE=app wan22_iphone_check.py pull wan22_debug results/wan22_iphone/phone/app_p0
                                   the same from the MobileDiffuser app's container instead of ANEProbe's
  wan22_iphone_check.py app --tag p0 --run app_p0     the MobileDiffuser app's debug dump (launch arguments
                                   --wan-autorun --wan-noise-dir in/t5_p0 --wan-dump) vs the reference ids, text
                                   embedding, latents and frame hash
"""
import argparse, filecmp, fnmatch, json, os, subprocess, sys, tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
MAC = RES / "wan22_mac"
PH = RES / "wan22_iphone"
N, D = 8190, 3072


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def describe(name, x, ref, x_in=None):
    """x vs ref; error also relative to the block's own change (ref - x_in) and without the largest channel."""
    e = x.astype(np.float64) - ref.astype(np.float64)
    ch = int(np.argmax((ref.astype(np.float64) ** 2).sum(0)))
    m = np.ones(ref.shape[1], bool)
    m[ch] = False
    r = dict(rel=rel(x, ref), rel_without_largest_channel=float(np.linalg.norm(e[:, m]) / np.linalg.norm(ref[:, m].astype(np.float64))),
             max_abs_err=float(np.abs(e).max()), nonfinite=int((~np.isfinite(x)).sum()), identical=bool(np.array_equal(x, ref)),
             largest_channel=ch)
    if x_in is not None:
        r["rel_of_block_change"] = float(np.linalg.norm(e) / np.linalg.norm(ref.astype(np.float64) - x_in.astype(np.float64)))
    print(f"{name}: " + json.dumps(r))
    return r


def cmd_block0(a):
    ref = np.fromfile(MAC / "phase1b/block0/ref_fp32.bin", np.float32).reshape(N, D)
    x_in = np.fromfile(MAC / "phase1b/block0/inputs/hidden.bin", np.float32).reshape(N, D)
    out = {}
    mac = None
    if (PH / "mac/block0/hidden_out.bin").exists():
        mac = np.fromfile(PH / "mac/block0/hidden_out.bin", np.float32).reshape(N, D)
        out["mac_ane_vs_fp32"] = describe("Mac ANE vs torch fp32", mac, ref, x_in)
    f = PH / "phone/block0/hidden_out.bin"
    if f.exists():
        ph = np.fromfile(f, np.float32).reshape(N, D)
        out["iphone_ane_vs_fp32"] = describe("iPhone ANE vs torch fp32", ph, ref, x_in)
        if mac is not None:
            out["iphone_vs_mac_ane"] = describe("iPhone ANE vs Mac ANE", ph, mac, x_in)
            d = np.abs(ph.astype(np.float64) - mac.astype(np.float64))
            print(f"  elements differing iPhone vs Mac: {int((d > 0).sum())} of {d.size}")
    else:
        print(f"(no phone output yet: {f})")
    (PH / "check_block0.json").write_text(json.dumps(out, indent=1))


def _device_env():
    """DEVICE, ANEPROBE_BUNDLE, APP_BUNDLE: environment first, then tools/ane_probe/device.env (see device.env.example)."""
    cfg = {}
    f = HERE.parent / "device.env"
    if f.exists():
        for line in f.read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if "=" in line:
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip()
    return {k: os.environ.get(k) or cfg.get(k) or d for k, d in
            (("DEVICE", ""), ("ANEPROBE_BUNDLE", "com.example.ANEProbe"), ("APP_BUNDLE", "com.example.MobileDiffuser"))}


_ENV = _device_env()
DEVICE = _ENV["DEVICE"]                                            # only `pull` talks to the phone
_B = os.environ.get("BUNDLE", "")                                  # BUNDLE=app: the MobileDiffuser app, else a bundle id
BUNDLE = _ENV["APP_BUNDLE"] if _B == "app" else (_B or _ENV["ANEPROBE_BUNDLE"])
DOM = ["--device", DEVICE, "--domain-type", "appDataContainer", "--domain-identifier", BUNDLE]


def pull(remote, local, only=None):
    """devicectl copies single files only: list Documents/<remote>, then copy file by file."""
    if not DEVICE:
        sys.exit("set DEVICE (xcrun devicectl list devices) in the environment or in tools/ane_probe/device.env")
    local = Path(local)
    local.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        j = Path(td) / "ls.json"
        subprocess.run(["xcrun", "devicectl", "device", "info", "files", *DOM, "--subdirectory", f"Documents/{remote}",
                        "-j", str(j)], check=True, capture_output=True)
        names = sorted(f["name"] for f in json.loads(j.read_text())["result"]["files"])
    names = [n for n in names if not any(m.startswith(n + "/") for m in names)]          # files only
    got = []
    for n in names:
        if only and not any(fnmatch.fnmatch(n, pat) for pat in only):
            continue
        dst = local / n
        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["xcrun", "devicectl", "device", "copy", "from", *DOM, "--source", f"Documents/{remote}/{n}",
                        "--destination", str(dst)], check=True, capture_output=True)
        got.append(n)
    return got


def cmd_pull(a):
    local = a.local or PH / "phone" / (a.remote[4:] if a.remote.startswith("out/") else a.remote)
    got = pull(a.remote, local, a.only.split(",") if a.only else None)
    tot = sum((Path(local) / n).stat().st_size for n in got)
    print(f"pulled {len(got)} files, {tot / 1e6:.1f} MB -> {local}")


S_T5, D_T5 = 256, 4096


def cmd_t5(a):
    P = {p["name"]: p for p in json.loads((MAC / "phase4/prompts.json").read_text())["prompts"]}
    out = {}
    for tag in a.tags.split(","):
        ph, mc = PH / "phone" / f"{a.run_prefix}{tag}", PH / "mac" / f"t5_{tag}"
        ids = np.fromfile(PH / f"stage/in/t5_{tag}/ids.i32", "<i4")
        L = len(ids)
        if tag in P:
            assert list(ids) == list(P[tag]["ids"]), f"{tag}: ids differ from prompts.json"
        e_ph = np.fromfile(ph / "text_emb.bin", np.float32).reshape(S_T5, D_T5)
        e_mc = np.fromfile(mc / "text_emb.bin", np.float32).reshape(S_T5, D_T5)
        r = dict(L=L, identical_to_mac=bool(np.array_equal(e_ph, e_mc)), rel_vs_mac=rel(e_ph[:L], e_mc[:L]),
                 pad_rows_zero=bool(np.all(e_ph[L:] == 0)), nonfinite=int((~np.isfinite(e_ph)).sum()),
                 max_abs=float(np.abs(e_ph).max()))
        same, diff = [], []
        for i in range(24):
            f1, f2 = ph / "dump" / f"hidden_after_{i:02d}.bin", mc / "dump" / f"hidden_after_{i:02d}.bin"
            if f1.exists() and f2.exists():
                (same if filecmp.cmp(f1, f2, shallow=False) else diff).append(i)
        r["layer_states_identical_to_mac"] = len(same)
        r["layer_states_different_from_mac"] = diff
        ref = MAC / f"phase4/final/E_ref/{tag}.npy"
        if ref.exists():
            E = np.load(ref).astype(np.float64)[:L]
            r["rel_vs_fp32_reference"] = rel(e_ph[:L], E)
            r["mac_rel_vs_fp32_reference"] = rel(e_mc[:L], E)
        tj = ph / "t5_timing.json"
        if tj.exists():
            t = json.loads(tj.read_text())
            pl = t["per_layer"]
            r["timing"] = dict(encoder_total_ms=t["encoder_total_ms"], layers_load_sum_ms=t["layers_load_sum_ms"],
                               layers_predict_sum_ms=t["layers_predict_sum_ms"], final_total_ms=t["final_total_ms"],
                               embedding_lookup_ms=t["embedding_lookup_ms"], prefetch=t.get("prefetch"),
                               wall_s_from_process_start=t.get("total_wall_s_from_process_start"),
                               peak_rss_mb=t.get("peak_rss_mb"),
                               per_layer_load_ms_min_median_max=[min(x["load_ms"] for x in pl),
                                                                 float(np.median([x["load_ms"] for x in pl])),
                                                                 max(x["load_ms"] for x in pl)],
                               per_layer_predict_ms_median=float(np.median([x["predict_ms"] for x in pl])),
                               residual_add_ms_sum=round(sum(x.get("residual_add_ms", 0) for x in pl), 1))
        out[tag] = r
        print(tag + ": " + json.dumps(r))
    (PH / f"check_{a.run_prefix.rstrip('_') or 't5'}.json").write_text(json.dumps(out, indent=1))


def timing_summary(t):
    r = dict(total_wall_s_from_process_start=t.get("total_wall_s_from_process_start"),
             total_wall_s_from_main=t.get("total_wall_s_from_main"), peak_rss_mb=t.get("peak_rss_mb"), prefetch=t.get("prefetch"))
    te = t.get("text_encoder")
    if isinstance(te, dict):
        r["text_encoder_ms"] = dict(total=te["encoder_total_ms"], load=te["layers_load_sum_ms"], predict=te["layers_predict_sum_ms"])
    tp = t.get("text_projection", {})
    r["text_projection_ms"] = tp.get("total_ms")
    r["small_models_load_ms"] = t.get("small_models_load_ms", {}).get("total")
    r["steps"] = []
    for s in t.get("steps", []):
        b = s["blocks"]
        pb = b["per_block"]
        r["steps"].append(dict(step=s["step"], wall_ms=s["step_wall_ms"], blocks_wall_ms=b["wall_ms"], load_sum_ms=b["load_sum_ms"],
                               predict_sum_ms=b["predict_sum_ms"], prefetch_wait_ms=b["prefetch_wait_ms"],
                               block_predict_ms_min_median_max=[min(x["predict_ms"] for x in pb),
                                                                float(np.median([x["predict_ms"] for x in pb])),
                                                                max(x["predict_ms"] for x in pb)],
                               block_load_ms_min_median_max=[min(x["load_ms"] for x in pb),
                                                             float(np.median([x["load_ms"] for x in pb])),
                                                             max(x["load_ms"] for x in pb)],
                               head_ms=s["head_ms"]["predict"], x0_nonfinite=s["x0_nonfinite"]))
    d = t.get("decoder")
    if isinstance(d, dict):
        r["decoder_ms"] = dict(total=d["total_ms"], load=d["load_ms"], predict_sum=d["predict_sum_ms"], frame_convert=d["frame_convert_ms"],
                               frames=d["frames_written"], nonfinite=d["nonfinite_values"])
    r["frames_file_write_ms"] = t.get("frames_file_write_ms")
    return r


def cmd_gen(a):
    ph, mac = PH / "phone" / a.run, MAC / f"phase4/gen/t5_{a.tag}"
    out = {"latents_vs_mac_from_text_run": {}}
    for f in ("x0_step1.bin", "x0_step2.bin", "x0_step3.bin", "x0_final.bin"):
        if (ph / f).exists() and (mac / f).exists():
            x, y = np.fromfile(ph / f, np.float32), np.fromfile(mac / f, np.float32)
            out["latents_vs_mac_from_text_run"][f] = dict(identical=bool(np.array_equal(x, y)), rel=rel(x, y),
                                                          nonfinite=int((~np.isfinite(x)).sum()), max_abs=float(np.abs(x).max()))
    fr, mfr = ph / "frames_u8.rgb", PH / "mac" / f"dec_{a.tag}" / "frames_u8.rgb"
    if fr.exists() and mfr.exists():
        x, y = np.fromfile(fr, np.uint8), np.fromfile(mfr, np.uint8)
        d = np.abs(x.astype(np.int16) - y.astype(np.int16))
        out["frames_vs_mac_decoder_on_mac_latent"] = dict(identical=bool(np.array_equal(x, y)), differing_values=int((d > 0).sum()),
                                                          max_abs_diff=int(d.max()), bytes=int(x.size))
    if (ph / "timing.json").exists():
        out["timing"] = timing_summary(json.loads((ph / "timing.json").read_text()))
    print(json.dumps(out, indent=1))
    (PH / f"check_{a.run}.json").write_text(json.dumps(out, indent=1))


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def cmd_app(a):
    """Debug dump of the MobileDiffuser app (Documents/wan22_debug pulled to phone/<run>) vs the references."""
    ph = PH / "phone" / a.run
    out = {}
    ref_ids = MAC / f"phase4/gen/work/inputs_t5_{a.tag}/ids.i32"
    if ref_ids.exists() and (ph / "ids.i32").exists():
        out["ids_identical"] = filecmp.cmp(ph / "ids.i32", ref_ids, shallow=False)
        out["tokens"] = (ph / "ids.i32").stat().st_size // 4
    ref_emb = PH / f"mac/t5_{a.tag}/text_emb.bin"
    if ref_emb.exists() and (ph / "text_emb.bin").exists():
        out["text_emb_identical"] = filecmp.cmp(ph / "text_emb.bin", ref_emb, shallow=False)
    if not a.seed_noise:
        for f in ("x0_step1.bin", "x0_step2.bin", "x0_step3.bin", "x0_final.bin"):
            r = MAC / f"phase4/gen/t5_{a.tag}" / f
            if r.exists() and (ph / f).exists():
                out[f + "_identical"] = filecmp.cmp(ph / f, r, shallow=False)
        summ = json.loads((PH / "summary.json").read_text())["generate_runs"]
        key = f"gen_{a.tag}"
        if key in summ and (ph / "frames_u8.rgb").exists():
            got = sha256(ph / "frames_u8.rgb")
            out["frames_sha256"] = got
            out["frames_identical_to_reference"] = got == summ[key]["sha256"]["frames_u8.rgb"]
    else:
        x = np.fromfile(ph / "x0_final.bin", np.float32)
        out["x0_final"] = dict(nonfinite=int((~np.isfinite(x)).sum()), max_abs=float(np.abs(x).max()), rms=float(np.sqrt((x.astype(np.float64) ** 2).mean())))
    if (ph / "timing.json").exists():
        t = json.loads((ph / "timing.json").read_text())
        st = t["stages"]
        blk = [x for x in st if x["name"].startswith("Block")]
        t5 = [x for x in st if x["name"].startswith("T5Layer")]
        out["timing"] = dict(phases_s=t["phases_s"], steps_s=t["steps_s"], prefetch=t["prefetch"], peak_rss_mb=t["peak_rss_mb"], tokens=t["tokens"],
                             truncated=t["truncated"], stage_totals_s=t["stage_totals_s"],
                             block_load_s_min_median_max=[min(x["load_s"] for x in blk), float(np.median([x["load_s"] for x in blk])), max(x["load_s"] for x in blk)],
                             block_predict_s_median=float(np.median([x["predict_s"] for x in blk])),
                             t5_load_s_min_median_max=[min(x["load_s"] for x in t5), float(np.median([x["load_s"] for x in t5])), max(x["load_s"] for x in t5)],
                             t5_predict_s_median=float(np.median([x["predict_s"] for x in t5])))
    print(json.dumps(out, indent=1))
    (PH / f"check_{a.run}.json").write_text(json.dumps(out, indent=1))


def cmd_media(a):
    sys.path.insert(0, str(HERE))
    import run_wan22_coreml as R
    fr = R.read_frames(PH / "phone" / a.run / "frames_u8.rgb")
    (PH / "media").mkdir(exist_ok=True)
    print(json.dumps(R.write_media(fr, a.name, PH / "media")))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("block0")
    c = sp.add_parser("pull")
    c.add_argument("remote")
    c.add_argument("local", nargs="?")
    c.add_argument("--only", default=None, help="comma-separated glob patterns")
    c = sp.add_parser("t5")
    c.add_argument("--tags", default="p0,p1,fox,egret")
    c.add_argument("--run-prefix", default="t5_")
    c = sp.add_parser("gen")
    c.add_argument("--tag", required=True)
    c.add_argument("--run", required=True)
    c = sp.add_parser("media")
    c.add_argument("--run", required=True)
    c.add_argument("--name", required=True)
    c = sp.add_parser("app")
    c.add_argument("--tag", required=True)
    c.add_argument("--run", required=True)
    c.add_argument("--seed-noise", action="store_true", help="run used seed noise: only sanity-check the latent")
    a = ap.parse_args()
    {"block0": cmd_block0, "pull": cmd_pull, "t5": cmd_t5, "gen": cmd_gen, "media": cmd_media, "app": cmd_app}[a.cmd](a)


if __name__ == "__main__":
    main()
