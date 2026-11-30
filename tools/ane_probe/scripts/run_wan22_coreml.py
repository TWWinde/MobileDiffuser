#!/usr/bin/env python3
"""FastWan2.2 TI2V-5B, phase 3: precomputed umT5 embeddings -> RGB frames in ONE native process
(results/wan_probe/wan_probe_run --generate), every model on the ANE through Core ML: TextProj, PatchEmbed,
Block00..29, Head, TaeDecoder (coreml_wan22_5b_480x832_81f/). No torch in the model path: torch is used here
only to draw the same noise tensors as phase 2 (torch.Generator().manual_seed(1042 / 2042)) and, in the
validation, to decode the phase-2 latent with the torch reference decoder for the frame comparison.

Runner input files (float32 row-major, latent layout [21,48,30,52] = torch latent[0].permute(1,0,2,3)):
  text_emb.bin [256,4096] (rows 0..L-1 = umT5 embedding, rest zero), text_bias.bin [256] (0 / log(512-L) / -1e4),
  noise_init.bin (phase1b/chain/latent_noise_seed42.npy), noise_1.bin (seed 1042), noise_2.bin (seed 2042).

Usage (python = sd35m-env/bin/python; the runner is always run under the memory watchdog):
  run_wan22_coreml.py generate --prompt p0 --tag p0 [--prefetch] [--dump-latents] [--no-media] [--no-compare]
        -> results/wan22_mac/phase3/<tag>/{frames_u8.rgb, x0_final.bin, x0_step*.bin, timing.json},
           phase3/<tag>.mp4, <tag>_sheet.png, <tag>_frame_{first,mid,last}.png, <tag>_compare.json
  run_wan22_coreml.py generate --text "..." --tag NAME [same options]     (phase 4) umT5 encoder on the ANE first
        (FastVideo tokenisation, L <= 255; runner --generate --token-ids) -> results/wan22_mac/phase4/gen/<tag>/...,
        gen/<tag>.mp4, gen/<tag>_sheet.png; no phase-2 comparison unless --compare-prompt p0|p1 is given
  run_wan22_coreml.py decode-check --prompt p0 [--decoder PATH] [--tag NAME]
        Core ML decoder (runner --decode) vs torch decode_frames on the identical phase-2 final latent
  run_wan22_coreml.py summary      -> phase3/summary.json, coreml_wan22_5b_480x832_81f/meta_phase3.json
"""
import argparse, hashlib, json, math, re, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MD = HERE.parent.parent.parent
STAGE = MD / "coreml_wan22_5b_480x832_81f"
RES = HERE.parent / "results" / "wan22_mac"
P3 = RES / "phase3"
P2 = RES / "phase2"
REF = RES / "phase1b" / "chain"
RUNNER = HERE.parent / "results" / "wan_probe" / "wan_probe_run"
LAT = (1, 48, 21, 30, 52)
NF, H, W = 81, 480, 832
P2_FINAL = {"p0": P2 / "p0_run2_x0_final.npy", "p1": P2 / "p1_x0_final.npy"}
P4GEN = RES / "phase4" / "gen"
P2_STEP = {"p0": lambda k: P2 / f"p0_run2_x0_step{k}.npy", "p1": lambda k: P2 / f"p1_x0_step{k}.npy"}


def plog(msg):
    P3.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    with open(P3 / "progress.log", "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def to_tchw(lat5):
    """[1,48,21,30,52] -> [21,48,30,52] float32 contiguous."""
    return np.ascontiguousarray(np.asarray(lat5, np.float32).reshape(LAT)[0].transpose(1, 0, 2, 3))


def wbin(path, a):
    np.ascontiguousarray(np.asarray(a, np.float32)).tofile(path)


def text_inputs(prompt):
    emb = np.load(RES / "embeds" / f"{prompt}.npy").astype(np.float32)
    L = json.loads((RES / "embeds" / "tokens.json").read_text())[prompt]["tokens"]
    assert emb.shape == (512, 4096) and np.all(emb[L:] == 0) and 0 < L < 255
    te = np.zeros((256, 4096), np.float32)
    te[:L] = emb[:L]
    tb = np.full(256, -1e4, np.float32)
    tb[:L] = 0.0
    tb[L] = math.log(512 - L)
    return te, tb, L


def tokenize_text(text):
    """FastVideo convention: tok([prompt], truncation=True, max_length=512, add_special_tokens=True), no padding."""
    from transformers import T5TokenizerFast
    tok = T5TokenizerFast.from_pretrained(str(STAGE / "tokenizer"))
    ids = tok([text], truncation=True, max_length=512, add_special_tokens=True)["input_ids"][0]
    if len(ids) > 255:
        sys.exit(f"prompt has {len(ids)} tokens > 255 (the stages are built for 256 text rows)")
    return ids


def write_inputs(d, prompt, text=None):
    import torch                                   # only to draw the phase-2 noise tensors
    d.mkdir(parents=True, exist_ok=True)
    if text is None:
        te, tb, L = text_inputs(prompt)
        wbin(d / "text_emb.bin", te)
        wbin(d / "text_bias.bin", tb)
    else:
        ids = tokenize_text(text)
        np.asarray(ids, "<i4").tofile(d / "ids.i32")
        (d / "text.json").write_text(json.dumps(dict(text=text, ids=ids, L=len(ids)), ensure_ascii=False))
        L = len(ids)
    wbin(d / "noise_init.bin", to_tchw(np.load(REF / "latent_noise_seed42.npy")))
    for i, seed in ((1, 1042), (2, 2042)):
        g = torch.Generator().manual_seed(seed)
        wbin(d / f"noise_{i}.bin", to_tchw(torch.randn(LAT, generator=g).numpy()))
    return L


def run_runner(cmd, log, limit):
    from wan_probe import watched, free_gb
    fg = free_gb()
    if fg < 9:
        plog(f"STOP: disk free {fg} GB < 9 GB")
        sys.exit(2)
    for attempt in (1, 2):
        st, wall, pk = watched(cmd, log, limit)
        if st == "ok":
            return dict(status=st, wall_s=round(wall, 2), watch=pk, attempt=attempt, disk_free_gb_before=fg)
        txt = Path(log).read_text()
        plog(f"runner attempt {attempt}: {st} {re.findall(r'ERROR: (.*)', txt)[-1:]}")
        if not st.startswith("killed: memory") or attempt == 2:
            plog("STOP: runner failed")
            sys.exit(3)
        time.sleep(60)


def read_frames(path):
    a = np.fromfile(path, np.uint8)
    assert a.size == NF * H * W * 3, a.size
    return a.reshape(NF, H, W, 3)


def frame_metrics(a, b):
    """a = ours, b = reference, uint8 [T,H,W,3]."""
    d = a.astype(np.int16) - b.astype(np.int16)
    mse = float((d.astype(np.float64) ** 2).mean())
    per = [float(10 * np.log10(255 ** 2 / m)) if m > 0 else None
           for m in (d.astype(np.float64) ** 2).reshape(len(a), -1).mean(1)]
    return dict(psnr_db=float(10 * np.log10(255 ** 2 / mse)) if mse > 0 else None, mse=mse,
                mean_abs_diff=float(np.abs(d).mean()), max_abs_diff=int(np.abs(d).max()),
                frac_pixels_diff_gt_8=float((np.abs(d) > 8).mean()),
                per_frame_psnr_min=min(p for p in per if p is not None) if any(p is not None for p in per) else None,
                per_frame_psnr_argmin=int(np.nanargmin([p if p is not None else np.nan for p in per]))
                if any(p is not None for p in per) else None, frames=len(a))


def torch_frames(prompt):
    """torch reference decoder on the phase-2 final latent (cached in phase3/work, deleted by `cleanup`)."""
    cache = P3 / "work" / f"torch_frames_{prompt}.npy"
    if cache.exists():
        return np.load(cache), json.loads(cache.with_suffix(".json").read_text())
    import wan22_taehv as TV
    m, _ = TV.load_decoder()
    fr, st, dt = TV.decode_frames(m, np.load(P2_FINAL[prompt]))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, fr)
    info = dict(latent=str(P2_FINAL[prompt]), decode_s=round(dt, 2), preclamp=st)
    cache.with_suffix(".json").write_text(json.dumps(info))
    return fr, info


def rel_l2(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def cos(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def write_media(frames, tag, base=None):
    import cv2
    import wan22_taehv as TV
    base = base or P3
    mp4 = str((base / f"{tag}.mp4").resolve())
    vw = cv2.VideoWriter(mp4, cv2.VideoWriter_fourcc(*"avc1"), 24, (W, H))
    assert vw.isOpened(), "avc1 VideoWriter failed"
    for fr in frames:
        vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    vw.release()
    cap = cv2.VideoCapture(mp4)
    back = 0
    while cap.read()[0]:
        back += 1
    cap.release()
    n = len(frames)
    idx = [int(round(v)) for v in np.linspace(0, n - 1, 12)]
    TV.save_png(base / f"{tag}_sheet.png", TV.sheet(frames, idx, 4))
    for nm, i in (("first", 0), ("mid", n // 2), ("last", n - 1)):
        TV.save_png(base / f"{tag}_frame_{nm}.png", frames[i])
    return dict(mp4=mp4, mp4_bytes=Path(mp4).stat().st_size, mp4_readback_frames=back, codec="avc1", fps=24,
                sheet_frames=idx)


def cmd_generate(a):
    base = P4GEN if a.text else P3
    out = base / a.tag
    inp = base / "work" / (f"inputs_{a.tag}" if a.text else f"inputs_{a.prompt}")
    L = write_inputs(inp, a.prompt, a.text)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.iterdir():                       # stale outputs of an earlier run of this tag
        f.unlink()
    if a.text:
        cmd = [RUNNER, "--generate", STAGE, "--inputs", inp, "--out", out, "--token-ids", inp / "ids.i32", "--steps", a.steps]
        if a.compare_prompt:
            a.prompt = a.compare_prompt
        else:
            a.no_compare_phase2 = True
    else:
        cmd = [RUNNER, "--generate", STAGE, "--inputs", inp, "--out", out, "--text-len", L, "--steps", a.steps]
    if a.prefetch:
        cmd.append("--prefetch")
    if a.dump_latents:
        cmd.append("--dump-latents")
    if a.no_decode:
        cmd.append("--no-decode")
    (base / "logs").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    w = run_runner(cmd, base / "logs" / f"generate_{a.tag}.log", a.limit)
    w["driver_runner_wall_s"] = round(time.time() - t0, 2)
    tim = json.loads((out / "timing.json").read_text())
    res = dict(prompt=a.prompt, text=a.text, tag=a.tag, text_len=L, prefetch=a.prefetch, watchdog=w, timing=tim,
               hashes={f.name: sha(f) for f in sorted(out.iterdir()) if f.suffix in (".rgb", ".bin")})
    plog(f"[{a.tag}] runner ok: wall {w['wall_s']}s, from process start {tim.get('total_wall_s_from_process_start')}s, "
         f"peak RSS {tim.get('peak_rss_mb')} MB, min avail {w['watch']['min_avail_gb']} GB")
    if a.text and getattr(a, "no_compare_phase2", False):
        if (out / "frames_u8.rgb").exists() and not a.no_media:
            res["media"] = write_media(read_frames(out / "frames_u8.rgb"), a.tag, base)
    elif not a.no_compare:
        cmpd = {}
        x0 = np.fromfile(out / "x0_final.bin", np.float32).reshape(21, 48, 30, 52)
        cmpd["x0_final_vs_phase2"] = dict(rel_l2=rel_l2(x0, to_tchw(np.load(P2_FINAL[a.prompt]))),
                                          cosine=cos(x0, to_tchw(np.load(P2_FINAL[a.prompt]))),
                                          nonfinite=int((~np.isfinite(x0)).sum()), ref=str(P2_FINAL[a.prompt]))
        for k in (1, 2, 3):
            f = out / f"x0_step{k}.bin"
            if f.exists():
                o = np.fromfile(f, np.float32).reshape(21, 48, 30, 52)
                r = to_tchw(np.load(P2_STEP[a.prompt](k)))
                cmpd[f"x0_step{k}_vs_phase2"] = dict(rel_l2=rel_l2(o, r), cosine=cos(o, r), ref=str(P2_STEP[a.prompt](k)))
        if (out / "frames_u8.rgb").exists():
            ours = read_frames(out / "frames_u8.rgb")
            ref, info = torch_frames(a.prompt)
            cmpd["frames_vs_torch_decoder_on_phase2_latent"] = dict(**frame_metrics(ours, ref), ref_info=info)
            if not a.no_media:
                res["media"] = write_media(ours, a.tag, base)
        res["compare"] = cmpd
        plog(f"[{a.tag}] compare: " + json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ('rel_l2', 'psnr_db', 'mean_abs_diff', 'max_abs_diff')}
                                                    for k, v in cmpd.items()}))
    (base / f"{a.tag}_compare.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


def cmd_decode_check(a):
    tag = a.tag or f"decode_{a.prompt}"
    out = P3 / "work" / tag
    out.mkdir(parents=True, exist_ok=True)
    lat = out / "latent.bin"
    wbin(lat, to_tchw(np.load(P2_FINAL[a.prompt])))
    cmd = [RUNNER, "--decode", STAGE, "--latent", lat, "--out", out]
    if a.decoder:
        cmd += ["--decoder", a.decoder]
    (P3 / "logs").mkdir(parents=True, exist_ok=True)
    w = run_runner(cmd, P3 / "logs" / f"{tag}.log", 1200)
    tim = json.loads((out / "timing.json").read_text())
    ours = read_frames(out / "frames_u8.rgb")
    ref, info = torch_frames(a.prompt)
    m = frame_metrics(ours, ref)
    res = dict(prompt=a.prompt, latent=str(P2_FINAL[a.prompt]), decoder=a.decoder or str(STAGE / "TaeDecoder.mlmodelc"),
               metrics=m, nonfinite_values=tim["decoder"]["nonfinite_values"], timing=tim, watchdog=w, ref_info=info,
               frames_sha256=sha(out / "frames_u8.rgb"))
    (P3 / f"{tag}.json").write_text(json.dumps(res, indent=1))
    for f in (lat, out / "frames_u8.rgb"):
        f.unlink()
    plog(f"[{tag}] PSNR {m['psnr_db']:.2f} dB, mean abs {m['mean_abs_diff']:.4f}, max abs {m['max_abs_diff']}, "
         f"nonfinite {res['nonfinite_values']}; decoder predict sum {tim['decoder']['predict_sum_ms']} ms "
         f"(median {tim['decoder']['predict_median_ms']}), total {tim['decoder']['total_ms']} ms")


def cmd_diag(a):
    """Where does the phase-3 vs phase-2 latent difference enter? (diagnostic; uses torch for the references)
    single-step runs from the IDENTICAL phase-2 step input (runner --first-step k --steps k), with the ANE
    TextProj and with TextProj bypassed by the torch fp32 compact text (as phase 2 used); plus one full 3-step
    run with the bypass."""
    import torch
    import wan22_parts as P
    import run_wan22_lowmem as R
    sig = R.check_sigmas()
    p = a.prompt
    base = P3 / "work" / f"inputs_{p}"
    L = write_inputs(base, p)
    parts = P.WanParts.from_file(str(STAGE / "small_parts.safetensors"))
    emb = torch.from_numpy(np.load(RES / "embeds" / f"{p}.npy").astype(np.float32))[None]
    text, _ = P.compact_text(parts.text(emb), L)
    tf = P3 / "work" / f"text_f32_{p}.bin"
    wbin(tf, text[0].numpy())
    noise = {1: np.fromfile(base / "noise_1.bin", np.float32), 2: np.fromfile(base / "noise_2.bin", np.float32)}
    ts = [1000, 757, 522]
    res = dict(prompt=p, note="x0 rel L2 vs phase 2 (layout [21,48,30,52])", single_step={}, full_bypass={})
    for k in (1, 2, 3):
        d = P3 / "work" / f"diag_in_{p}_s{k}"
        d.mkdir(parents=True, exist_ok=True)
        for f in ("text_emb.bin", "text_bias.bin", "noise_1.bin", "noise_2.bin"):
            (d / f).write_bytes((base / f).read_bytes())
        if k == 1:
            x = np.fromfile(base / "noise_init.bin", np.float32)
        else:
            s = sig[ts[k - 1]]
            x = (1 - s) * to_tchw(np.load(P2_STEP[p](k - 1))).ravel() + s * noise[k - 1]
        wbin(d / "noise_init.bin", x)
        for bypass in (False, True):
            out = P3 / "work" / f"diag_out_{p}_s{k}_{'bypass' if bypass else 'ane'}"
            out.mkdir(parents=True, exist_ok=True)
            cmd = [RUNNER, "--generate", STAGE, "--inputs", d, "--out", out, "--text-len", L, "--steps", k,
                   "--first-step", k, "--no-decode", "--dump-latents"] + (["--text-f32", tf] if bypass else [])
            run_runner(cmd, P3 / "logs" / f"diag_{p}.log", 600)
            o = np.fromfile(out / f"x0_step{k}.bin", np.float32)
            r = to_tchw(np.load(P2_STEP[p](k))).ravel()
            res["single_step"][f"step{k}_{'text_torch_fp32' if bypass else 'text_ane'}"] = dict(rel_l2=rel_l2(o, r), cosine=cos(o, r))
            for f in out.iterdir():
                f.unlink()
            out.rmdir()
        for f in d.iterdir():
            f.unlink()
        d.rmdir()
    out = P3 / "work" / f"diag_out_{p}_full_bypass"
    out.mkdir(parents=True, exist_ok=True)
    run_runner([RUNNER, "--generate", STAGE, "--inputs", base, "--out", out, "--text-len", L, "--no-decode",
                "--dump-latents", "--text-f32", tf], P3 / "logs" / f"diag_{p}.log", 900)
    ours_ane = P3 / a.ane_tag
    for k in (1, 2, 3):
        o = np.fromfile(out / f"x0_step{k}.bin", np.float32)
        r = to_tchw(np.load(P2_STEP[p](k))).ravel()
        e = dict(vs_phase2_rel_l2=rel_l2(o, r))
        f3 = ours_ane / f"x0_step{k}.bin"
        if f3.exists():
            q = np.fromfile(f3, np.float32)
            e["vs_phase3_ane_text_rel_l2"] = rel_l2(o, q)
            e["phase3_ane_text_vs_phase2_rel_l2"] = rel_l2(q, r)
        res["full_bypass"][f"step{k}"] = e
    for f in out.iterdir():
        f.unlink()
    out.rmdir()
    tf.unlink()
    (P3 / f"diag_{p}.json").write_text(json.dumps(res, indent=1))
    plog(f"[diag {p}] {json.dumps(res)}")


def cmd_diag2(a):
    """Sensitivity of one step (step a.step of p0) to the block-0 input: phase-2 style chain (runner --chain, torch
    fp32 patchify / text / head as in phase 2) with hidden = (a) torch patchify (must reproduce phase 2),
    (b) the ANE PatchEmbed output, (c) torch patchify + gaussian noise of the same relative size as (b) - (a).
    Also (d): ANE Head on the (a) chain output instead of the torch head."""
    import torch
    import wan22_parts as P
    import run_wan22_lowmem as R
    torch.set_grad_enabled(False)
    sig = R.check_sigmas()
    p, k = a.prompt, a.step
    ts = [1000, 757, 522]
    t = ts[k - 1]
    base = P3 / "work" / f"inputs_{p}"
    L = write_inputs(base, p)
    parts = P.WanParts.from_file(str(STAGE / "small_parts.safetensors"))
    emb = torch.from_numpy(np.load(RES / "embeds" / f"{p}.npy").astype(np.float32))[None]
    text, bias = P.compact_text(parts.text(emb), L)
    if k == 1:
        x = torch.from_numpy(np.load(REF / "latent_noise_seed42.npy")).float().reshape(LAT)
    else:
        s = sig[t]
        nz = torch.from_numpy(np.fromfile(base / f"noise_{k - 1}.bin", np.float32).reshape(21, 48, 30, 52)).permute(1, 0, 2, 3)[None]
        x = (1 - s) * torch.from_numpy(np.load(P2_STEP[p](k - 1))).float().reshape(LAT) + s * nz
    mod, shift, scale, _ = parts.time(float(t))
    work = P3 / "work" / "diag2"
    work.mkdir(parents=True, exist_ok=True)
    wbin(work / "text.bin", text.numpy())
    wbin(work / "text_bias.bin", bias.numpy())
    wbin(work / "mod.bin", mod.numpy())
    for nm in ("rope_cos", "rope_sin"):
        (work / f"{nm}.bin").write_bytes((STAGE / f"{nm}.bin").read_bytes())
    h_t = parts.patchify(x)
    # ANE PatchEmbed output via the single-model runner mode
    pe = work / "pe"
    pe.mkdir(exist_ok=True)
    wbin(pe / "latent.bin", x[0].permute(1, 0, 2, 3).numpy())
    run_runner([RUNNER, STAGE / "PatchEmbed.mlmodelc", "--predict", 0, "--inputs", pe, "--out", pe / "out.bin"],
               P3 / "logs" / "diag2.log", 300)
    h_a = torch.from_numpy(np.fromfile(pe / "out.bin", np.float32)).reshape(1, 8190, 3072)
    dh = float((h_a - h_t).norm() / h_t.norm())
    g = torch.Generator().manual_seed(7)
    h_n = h_t + torch.randn(h_t.shape, generator=g) * (h_a - h_t).norm() / math.sqrt(h_t.numel())
    ref = to_tchw(np.load(P2_STEP[p](k))).ravel()
    res = dict(prompt=p, step=k, t=t, hidden_rel_diff_ane_patch_vs_torch=dh, cases={})
    for nm, h in (("torch_patchify", h_t), ("ane_patchembed", h_a), ("torch_patchify_plus_noise", h_n)):
        wbin(work / "hidden.bin", h.numpy())
        run_runner([RUNNER, "--chain", STAGE, "--inputs", work, "--range", "0-29", "--out", work / "hidden_out.bin"],
                   P3 / "logs" / "diag2.log", 600)
        out = torch.from_numpy(np.fromfile(work / "hidden_out.bin", np.float32)).reshape(1, 8190, 3072)
        v = parts.head(out, shift, scale, (21, 30, 52))
        x0 = (x - sig[t] * v)[0].permute(1, 0, 2, 3).numpy().ravel()
        c = dict(x0_rel_l2_vs_phase2=rel_l2(x0, ref))
        if nm == "torch_patchify":
            # (d) ANE head on the same chain output
            hd = work / "hd"
            hd.mkdir(exist_ok=True)
            (hd / "hidden.bin").write_bytes((work / "hidden_out.bin").read_bytes())
            (hd / "head_mod.bin").write_bytes((STAGE / f"head_t{t}.bin").read_bytes())
            run_runner([RUNNER, STAGE / "Head.mlmodelc", "--predict", 0, "--inputs", hd, "--out", hd / "out.bin"],
                       P3 / "logs" / "diag2.log", 300)
            va = np.fromfile(hd / "out.bin", np.float32).reshape(21, 48, 30, 52)
            vt = v[0].permute(1, 0, 2, 3).numpy()
            x0h = (x[0].permute(1, 0, 2, 3).numpy() - sig[t] * va).ravel()
            c["ane_head_v_rel_l2_vs_torch_head"] = rel_l2(va, vt)
            c["x0_with_ane_head_rel_l2_vs_phase2"] = rel_l2(x0h, ref)
            for f in hd.iterdir():
                f.unlink()
            hd.rmdir()
        res["cases"][nm] = c
        plog(f"[diag2 {p} step {k}] {nm}: {json.dumps(c)}")
    for d in (pe, work):
        for f in d.iterdir():
            if f.is_file():
                f.unlink()
    pe.rmdir()
    work.rmdir()
    (P3 / f"diag2_{p}_step{k}.json").write_text(json.dumps(res, indent=1))
    plog(f"[diag2 {p} step {k}] {json.dumps(res)}")


def cmd_cleanup(a):
    w = P3 / "work"
    for f in sorted(w.glob("torch_frames_*")):
        f.unlink()
    for d in sorted(w.glob("inputs_*")) + sorted(w.glob("decode_*")):
        if d.is_dir():
            for f in d.iterdir():
                f.unlink()
            d.rmdir()
    print("work left:", [str(p) for p in w.rglob("*")])


def jload(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def cmd_summary(a):
    from wan_probe import du_mb, free_gb
    S = {}
    S["torch_exactness"] = dict(decoder_chunk_vs_stream=jload(P3 / "tae_torch_check.json"),
                                parts=jload(P3 / "parts_torch_check.json"))
    models = {}
    for nm in ("TextProj", "PatchEmbed", "Head", "TaeDecoder"):
        mc = STAGE / f"{nm}.mlmodelc"
        models[nm] = dict(path=str(mc), size_mb=du_mb(mc), check=jload(P3 / f"check_{nm}.json"),
                          placement=jload(P3 / f"placement_{nm}_cold.json"),
                          placement_warm=jload(P3 / f"placement_{nm}_warm.json"),
                          convert=jload(P3 / f"convert_{nm}.json"))
    S["models"] = models
    S["decoder_variants"] = {nm: dict(placement_cold=jload(P3 / f"placement_{nm}_cold.json"),
                                      placement_warm=jload(P3 / f"placement_{nm}_warm.json"),
                                      decode_check_p0=jload(P3 / f"decode_{nm}_p0.json"))
                             for nm in ("TaeDecoder", "TaeDecoderUnrolled", "TaeDecoderChunk3")}
    S["decoder_choice"] = jload(P3 / "decoder_choice.json")
    S["decode_check"] = {p: jload(P3 / f"decode_{p}.json") for p in ("p0", "p1")}
    runs = {}
    for f in sorted(P3.glob("*_compare.json")):
        runs[f.name[:-len("_compare.json")]] = jload(f)
    S["runs"] = runs
    S["determinism"] = jload(P3 / "determinism.json")
    S["chain_mode_regression"] = jload(P3 / "chain_mode_check.json")
    S["disk_free_gb"] = free_gb()
    (P3 / "summary.json").write_text(json.dumps(S, indent=1))
    meta = dict(
        phase=3, date=time.strftime("%Y-%m-%d"),
        note="Non-block parts and the taew2_2 decoder as Core ML stages (fp16 weights, fp16 I/O, iOS18 mlprogram, "
             "all ops on the ANE). Driver: tools/ane_probe/scripts/run_wan22_coreml.py; conversion and checks: "
             "wan22_coreml_parts.py; runner: tools/ane_probe/results/wan_probe/wan_probe_run --generate / --decode.",
        latent_layout="[21,48,30,52] = torch latent[0].permute(1,0,2,3) (frames as batch)",
        models={
            "TextProj.mlmodelc": dict(inputs={"text_emb": [1, 256, 4096]}, outputs={"text": [1, 256, 3072]},
                                      note="tx2(gelu_tanh(tx1(x))); gelu written as h/(1+exp(-2z)) with clamps; weights "
                                           "pre-scaled by powers of two (16, 32) and outputs divided back. Caller: rows "
                                           "0..L-1 = embedding, rest 0; after the call zero rows L+1..255 (row L = pad "
                                           "row); text_bias = 0 (< L), log(512-L) (L), -1e4 (rest)."),
            "PatchEmbed.mlmodelc": dict(inputs={"latent": [21, 48, 30, 52]}, outputs={"hidden": [1, 8190, 3072]},
                                        note="Conv2d k2 s2 (squeezed Conv3d weight), tokens ordered (t, h, w)"),
            "Head.mlmodelc": dict(inputs={"hidden": [1, 8190, 3072], "head_mod": [1, 2, 3072]},
                                  outputs={"v": [21, 48, 30, 52]},
                                  note="layer_norm(h/16, eps 1e-6/256) * (1 + scale) + shift (head_mod row 0 = shift, "
                                       "row 1 = scale), linear 3072->192 with rows permuted to (c, ph, pw), weights x16, "
                                       "reshape [21,15,26,192] -> [21,192,15,26] -> pixel_shuffle(2)"),
            "TaeDecoder.mlmodelc": dict(inputs=dict(lat=[1, 48, 30, 52], **{k: list(v) for k, v in _mem_shapes().items()}),
                                        outputs=dict(frames=[4, 3, 480, 832],
                                                     **{k.replace("mem_", "mem_out_"): list(v) for k, v in _mem_shapes().items()}),
                                        note="one latent frame of taew2_2 per call; mem_bm = previous frame's input of "
                                             "MemBlock m of decoder block b (zeros for frame 0); feed mem_out_bm back as "
                                             "mem_bm; frames clamped to [0,1]; drop the first 3 output frames of the video"),
        },
        constants={"mod_t{1000,757,522}.bin": "float32 [6,3072] block modulation (WanParts.time(t) mod)",
                   "head_t{1000,757,522}.bin": "float32 [2,3072] row 0 shift, row 1 scale of the output head",
                   "rope_cos.bin / rope_sin.bin": "float32 [8190,128] raw copies of the .npy tables",
                   "sampler.json": "timesteps and sigmas"},
        runner_modes=["--generate STAGE --inputs DIR --out DIR --text-len L [--steps 3] [--prefetch] [--no-decode] "
                      "[--dump-latents] [--decoder PATH]", "--decode STAGE --latent FILE --out DIR [--decoder PATH]"],
        sizes_mb={nm: models[nm]["size_mb"] for nm in models},
    )
    (STAGE / "meta_phase3.json").write_text(json.dumps(meta, indent=1))
    print("summary + meta_phase3 written")


def _mem_shapes():
    return {f"mem_{b}{m}": s for b, s in enumerate([(1, 256, 30, 52), (1, 128, 60, 104), (1, 64, 120, 208)])
            for m in range(3)}


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("generate")
    c.add_argument("--prompt", default="p0")
    c.add_argument("--tag", required=True)
    c.add_argument("--steps", type=int, default=3)
    c.add_argument("--prefetch", action="store_true")
    c.add_argument("--dump-latents", action="store_true")
    c.add_argument("--no-decode", action="store_true")
    c.add_argument("--no-media", action="store_true")
    c.add_argument("--no-compare", action="store_true")
    c.add_argument("--limit", type=float, default=1500)
    c.add_argument("--text", default=None, help="phase 4: encode this prompt with the umT5 ANE stages")
    c.add_argument("--compare-prompt", default=None, help="with --text: compare against phase-2 results of p0 / p1")
    c = sp.add_parser("decode-check")
    c.add_argument("--prompt", default="p0")
    c.add_argument("--decoder")
    c.add_argument("--tag")
    c = sp.add_parser("diag")
    c.add_argument("--prompt", default="p0")
    c.add_argument("--ane-tag", default="p0_warmup")
    c = sp.add_parser("diag2")
    c.add_argument("--prompt", default="p0")
    c.add_argument("--step", type=int, default=2)
    sp.add_parser("cleanup")
    sp.add_parser("summary")
    a = ap.parse_args()
    {"generate": cmd_generate, "decode-check": cmd_decode_check, "cleanup": cmd_cleanup, "diag": cmd_diag, "diag2": cmd_diag2, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
