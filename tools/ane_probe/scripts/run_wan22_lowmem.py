#!/usr/bin/env python3
"""FastWan2.2 TI2V-5B (3-step DMD) sampler on the Apple Neural Engine, one Core ML stage per transformer block.

The small parts (patchify, text projection, timestep modulation, output head + unpatchify) run in torch on the
CPU (wan22_parts.WanParts); the 30 blocks run in ONE call per step of the Swift chain runner
(results/wan_probe/wan_probe_run --chain), which loads Block i, predicts, releases it, and feeds the Float16
output straight into Block i+1. Inputs/outputs go through float32 files in --work (overwritten every step).

Sampler (FastVideo, verified): no CFG; timesteps [1000, 757, 522] passed raw to the transformer; sigma from the
shift-8 table (k = 1..1000, s = k/1000, sigma = 8 s / (1 + 7 s), table timestep = 1000 sigma; nearest table
timestep); v = model(x, t); x0 = x - sigma v; x <- (1 - sigma_next) x0 + sigma_next * fresh noise; result x0.
Initial latent: --latent .npy (default phase1b/chain/latent_noise_seed42.npy); fresh noises from
torch.Generator().manual_seed(s) for s in --noise-seeds (default 1042,2042), torch.randn([1,48,21,30,52]).
(These seeds are our own convention; they need not match FastVideo's random stream.)

Usage (python = sd35m-env/bin/python; run it under wan22_watch.py; every chain call is itself watched):
  run_wan22_lowmem.py sample --prompt p0 --tag p0 [--steps 3] [--prefetch] [--validate] [--chain-limit 300]
      writes results/wan22_mac/phase2/<tag>_x0_final.npy, <tag>_x0_step{1,2,3}.npy, <tag>_timing.json;
      --validate: step 1 dumps the outputs of blocks 0,1,9,10,19,20,28,29 and compares them, the head output
      and x0 with the PyTorch reference chain (phase1b/chain) -> phase2/validation.json (dumps then deleted).
  run_wan22_lowmem.py sigmas        print and assert the sigma table values
"""
import argparse, json, math, os, re, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wan22_parts as P  # noqa: E402

MD = HERE.parent.parent.parent
STAGE = MD / "coreml_wan22_5b_480x832_81f"
RES = HERE.parent / "results" / "wan22_mac"
P2 = RES / "phase2"
REF = RES / "phase1b" / "chain"
RUNNER = HERE.parent / "results" / "wan_probe" / "wan_probe_run"
LAT = (1, 48, 21, 30, 52)
FHW = (21, 30, 52)
TIMESTEPS = [1000, 757, 522]
DUMPS = [0, 1, 9, 10, 19, 20, 28, 29]
torch.set_grad_enabled(False)


def plog(msg):
    P2.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    with open(P2 / "progress.log", "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def sigma_table(shift=8.0, n=1000):
    s = np.arange(1, n + 1, dtype=np.float64) / n
    sig = shift * s / (1 + (shift - 1) * s)
    return sig * n, sig                      # table timesteps, sigmas


def sigma_of(t):
    ts, sig = sigma_table()
    return float(sig[int(np.argmin(np.abs(ts - t)))])


def check_sigmas():
    vals = {t: sigma_of(t) for t in TIMESTEPS}
    for t, want in ((1000, 1.0), (757, 0.756757), (522, 0.521739)):
        assert abs(vals[t] - want) < 5e-7, (t, vals[t], want)
    return vals


def stats(x):
    x = x.double()
    return dict(rms=float(x.pow(2).mean().sqrt()), maxabs=float(x.abs().max()), mean=float(x.mean()),
                nonfinite=int((~torch.isfinite(x)).sum()))


def compare(a, b, chan_dim):
    """a = ours, b = reference. Relative L2 overall and without the reference's top-energy channel, cosine."""
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    a, b = a.reshape(b.shape), b
    dims = [d for d in range(b.ndim) if d != chan_dim]
    e = b.pow(2).sum(dims)
    top = int(e.argmax())
    keep = torch.ones(b.shape[chan_dim], dtype=torch.bool)
    keep[top] = False
    ak, bk = a.index_select(chan_dim, keep.nonzero().flatten()), b.index_select(chan_dim, keep.nonzero().flatten())
    return dict(rel_l2=float((a - b).norm() / b.norm()), rel_l2_excl_top=float((ak - bk).norm() / bk.norm()),
                top_channel=top, top_channel_energy_share=float(e[top] / e.sum()),
                cosine=float((a * b).sum() / (a.norm() * b.norm())), nonfinite=int((~torch.isfinite(a)).sum()),
                maxabs_ours=float(a.abs().max()), maxabs_ref=float(b.abs().max()))


def write_bin(path, t):
    np.ascontiguousarray(t.detach().numpy().astype(np.float32)).tofile(path)


def parse_total(txt):
    m = re.findall(r"^TOTAL (.*)$", txt, re.M)
    if not m:
        return {}
    kv = m[-1].split()
    r = {kv[i]: float(kv[i + 1]) for i in range(0, len(kv) - 1, 2)}
    r["per_block"] = [dict(block=int(b), load_ms=float(l), predict_ms=float(p))
                      for b, l, p in re.findall(r"^block (\d+) load_ms ([\d.]+) predict_ms ([\d.]+)", txt, re.M)]
    return r


def run_chain(work, log, limit, prefetch=False, dumps=None, tag="chain"):
    from wan_probe import watched, free_gb
    fg = free_gb()
    if fg < 8:
        plog(f"STOP: disk free {fg} GB < 8 GB before {tag}")
        sys.exit(2)
    cmd = [RUNNER, "--chain", STAGE, "--inputs", work, "--range", "0-29", "--out", work / "hidden_out.bin"]
    if prefetch:
        cmd.append("--prefetch")
    if dumps:
        cmd += ["--dump", ",".join(map(str, dumps)), "--dump-dir", work]
    for attempt in (1, 2):
        t0 = time.time()
        st, wall, pk = watched(cmd, log, limit)
        txt = Path(log).read_text().rsplit("$ " + str(RUNNER), 1)[-1]
        if st == "ok":
            r = parse_total(txt)
            r.update(chain_wall_s=round(time.time() - t0, 2), watch=pk, attempt=attempt, disk_free_gb_before=fg)
            return r
        plog(f"{tag}: attempt {attempt} {st} (wall {wall:.0f}s, {pk}) err={re.findall(r'ERROR: (.*)', txt)[-1:]}")
        if not st.startswith("killed: memory") or attempt == 2:
            plog(f"STOP at {tag}: {st}")
            sys.exit(3)
        time.sleep(60)


def cmd_sample(a):
    sig = check_sigmas()
    P2.mkdir(parents=True, exist_ok=True)
    work = P2 / "work"
    work.mkdir(parents=True, exist_ok=True)
    logs = P2 / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    tim = dict(prompt=a.prompt, tag=a.tag, prefetch=a.prefetch, steps=[], sigmas={str(k): v for k, v in sig.items()},
               noise_seeds=a.noise_seeds, latent=str(a.latent))
    T0 = time.time()
    t = time.time()
    parts = P.WanParts.from_file(str(STAGE / "small_parts.safetensors"))
    emb = torch.from_numpy(np.load(RES / "embeds" / f"{a.prompt}.npy"))[None]
    L = json.loads((RES / "embeds" / "tokens.json").read_text())[a.prompt]["tokens"]
    text512 = parts.text(emb)
    text, bias = P.compact_text(text512, L)
    tim["setup_parts_s"] = round(time.time() - t, 2)
    t = time.time()
    write_bin(work / "text.bin", text)
    write_bin(work / "text_bias.bin", bias)
    for nm in ("rope_cos", "rope_sin"):
        np.load(STAGE / f"{nm}.npy").astype(np.float32).tofile(work / f"{nm}.bin")
    tim["setup_io_s"] = round(time.time() - t, 2)
    tim["text_L"] = L
    x = torch.from_numpy(np.load(a.latent)).float().reshape(LAT)
    seeds = [int(s) for s in a.noise_seeds.split(",")]
    steps = TIMESTEPS[:a.steps]
    # input sanity vs the phase-1b block-0 inputs (p0, t = 1000, seed-42 latent)
    chk = {}
    for i, tt in enumerate(steps):
        rec = dict(step=i + 1, t=tt, sigma=sig[tt])
        tp = time.time()
        mod, shift, scale, _ = parts.time(float(tt))
        hidden = parts.patchify(x)
        rec["parts_in_s"] = round(time.time() - tp, 2)
        if i == 0 and a.prompt == "p0" and Path(a.latent).resolve() == (REF / "latent_noise_seed42.npy").resolve():
            b0 = RES / "phase1b" / "block0" / "inputs"
            for nm, v in (("hidden", hidden), ("mod", mod), ("text", text), ("text_bias", bias)):
                ref = torch.from_numpy(np.fromfile(b0 / f"{nm}.bin", dtype=np.float32))
                chk[nm] = float((v.flatten() - ref).abs().max())
            plog(f"[{a.tag}] step-1 inputs vs phase1b block0 inputs (max abs diff): {chk}")
        tio = time.time()
        write_bin(work / "hidden.bin", hidden)
        write_bin(work / "mod.bin", mod)
        rec["write_s"] = round(time.time() - tio, 2)
        del hidden
        dumps = DUMPS if (a.validate and i == 0) else None
        limit = a.first_limit if (i == 0 and a.first_limit) else a.chain_limit
        ch = run_chain(work, logs / f"chain_{a.tag}_step{i + 1}.log", limit, a.prefetch, dumps, f"{a.tag} step {i + 1}")
        rec["chain"] = {k: v for k, v in ch.items() if k != "per_block"}
        rec["chain_per_block"] = ch.get("per_block")
        tio = time.time()
        out = torch.from_numpy(np.fromfile(work / "hidden_out.bin", dtype=np.float32)).reshape(1, 8190, 3072)
        rec["read_s"] = round(time.time() - tio, 2)
        th = time.time()
        v = parts.head(out, shift, scale, FHW)
        s = sig[tt]
        x0 = x - s * v
        rec["parts_head_s"] = round(time.time() - th, 2)
        rec["hidden_out"] = stats(out)
        rec["v"] = stats(v)
        rec["x0"] = stats(x0)
        if dumps:
            val = dict(prompt=a.prompt, t=tt, latent=str(a.latent), note="free-running ANE chain (each block fed the "
                       "previous ANE block's Float16 output) vs PyTorch fp32 reference chain; ref checkpoints stored fp16",
                       blocks={})
            for b in DUMPS:
                ours = torch.from_numpy(np.fromfile(work / f"hidden_after_{b:02d}.bin", dtype=np.float32))
                ref = torch.from_numpy(np.load(REF / f"hidden_ref_after_{b:02d}.npy").astype(np.float32))
                val["blocks"][f"{b:02d}"] = compare(ours.reshape(ref.shape), ref, chan_dim=ref.ndim - 1)
                (work / f"hidden_after_{b:02d}.bin").unlink()
                plog(f"[{a.tag}] block {b:02d} {json.dumps(val['blocks'][f'{b:02d}'])}")
            vref = torch.from_numpy(np.load(REF / "velocity_t1000.npy"))
            xref = torch.from_numpy(np.load(REF / "x0_pred_t1000.npy"))
            val["velocity"] = compare(v, vref.reshape(LAT), chan_dim=1)
            val["x0"] = compare(x0, xref.reshape(LAT), chan_dim=1)
            val["input_check_maxabs"] = chk
            plog(f"[{a.tag}] velocity {json.dumps(val['velocity'])}")
            plog(f"[{a.tag}] x0 {json.dumps(val['x0'])}")
            (P2 / "validation.json").write_text(json.dumps(val, indent=1))
        tio = time.time()
        np.save(P2 / f"{a.tag}_x0_step{i + 1}.npy", x0.numpy().astype(np.float32))
        rec["save_s"] = round(time.time() - tio, 2)
        if i + 1 < len(steps):
            sn = sig[steps[i + 1]]
            g = torch.Generator().manual_seed(seeds[i])
            x = (1 - sn) * x0 + sn * torch.randn(LAT, generator=g)
        rec["python_overhead_s"] = round(rec["parts_in_s"] + rec["write_s"] + rec["read_s"] + rec["parts_head_s"]
                                         + rec["save_s"], 2)
        tim["steps"].append(rec)
        c = rec["chain"]
        plog(f"[{a.tag}] step {i + 1} t={tt} sigma={s:.6f}: chain wall {c['chain_wall_s']}s (load sum "
             f"{c.get('load_sum_ms', 0) / 1000:.2f}s, predict sum {c.get('predict_sum_ms', 0) / 1000:.2f}s, peak RSS "
             f"{c.get('peak_rss_mb')} MB, min avail {c['watch']['min_avail_gb']} GB); python {rec['python_overhead_s']}s; "
             f"x0 rms {rec['x0']['rms']:.4f} max {rec['x0']['maxabs']:.3f} nonfinite {rec['x0']['nonfinite']}")
    np.save(P2 / f"{a.tag}_x0_final.npy", x0.numpy().astype(np.float32))
    tim["total_s"] = round(time.time() - T0, 2)
    (P2 / f"{a.tag}_timing.json").write_text(json.dumps(tim, indent=1))
    plog(f"[{a.tag}] done total {tim['total_s']}s")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("sample")
    c.add_argument("--prompt", default="p0")
    c.add_argument("--tag", required=True)
    c.add_argument("--latent", default=str(REF / "latent_noise_seed42.npy"))
    c.add_argument("--noise-seeds", default="1042,2042")
    c.add_argument("--steps", type=int, default=3)
    c.add_argument("--prefetch", action="store_true")
    c.add_argument("--validate", action="store_true")
    c.add_argument("--chain-limit", type=float, default=300)
    c.add_argument("--first-limit", type=float, default=0, help="wall limit of the step-1 chain (cold compile pass)")
    sp.add_parser("sigmas")
    a = ap.parse_args()
    if a.cmd == "sigmas":
        print(json.dumps(check_sigmas()))
    else:
        cmd_sample(a)


if __name__ == "__main__":
    main()
