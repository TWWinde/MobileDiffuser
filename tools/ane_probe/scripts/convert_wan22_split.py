#!/usr/bin/env python3
"""FastWan2.2 TI2V-5B (3-step distilled, FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers) denoiser ->
one Core ML stage per transformer block (ANE, static 81 frames @ 480x832: N = 21*15*26 = 8190 tokens).

Weights are streamed from Hugging Face by HTTP Range (see wan22_http.py); the 10 GB transformer file is
never stored. Block stages reuse wan_probe.py: WanBlockANE (64 query chunks, 3 cross-attention chunks,
FFN split in pieces of 2048, half-split RoPE as inputs), fp16 iOS18 mlprogram, int8 linear weights.

Stage I/O: hidden [1,8190,3072], text [1,512,3072], mod [1,6,3072], rope_cos/rope_sin [8190,128]
           -> hidden_out [1,8190,3072]

Usage (python = sd35m-env/bin/python; heavy steps run as children under the watchdog):
  convert_wan22_split.py index          headers of transformer + 3 text-encoder shards -> results/wan22_mac/index/
  convert_wan22_split.py smallfiles     tokenizer/* and the small configs -> stage folder
  convert_wan22_split.py parts          condition_embedder / patch_embedding / head -> stage/small_parts.safetensors
                                        (+ strict load into diffusers modules)
  convert_wan22_split.py rope           rope_cos.npy / rope_sin.npy -> stage folder
  convert_wan22_split.py convert --block I --out DIR   (child) fetch block I, convert, int8, compile -> DIR/BlockII.mlmodelc
  (block 0 go/no-go with real inputs: wan22_block0.py run)
  convert_wan22_split.py blocks [--from 1 --to 29]     resumable conversion loop with progress.log
  convert_wan22_split.py loadcheck --block I           ANE load + placement of a converted block (no timing data)
  convert_wan22_split.py meta           write stage/meta.json
"""
import argparse, json, math, os, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wan22_http as H  # noqa: E402

PY = sys.executable
MD = HERE.parent.parent.parent                      # .../MobileDiffuser
STAGE = MD / "coreml_wan22_5b_480x832_81f"
RES = HERE.parent / "results" / "wan22_mac"
LOGS = RES / "logs"
PROGRESS = RES / "progress.log"
RUNNER = HERE.parent / "results" / "wan_probe" / "wan_probe_run"

TF = "transformer/diffusion_pytorch_model.safetensors"
TE = [f"text_encoder/model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)]
SMALL = ["model_index.json", "scheduler/scheduler_config.json", "transformer/config.json",
         "text_encoder/config.json", "text_encoder/model.safetensors.index.json",
         "tokenizer/special_tokens_map.json", "tokenizer/spiece.model", "tokenizer/tokenizer.json",
         "tokenizer/tokenizer_config.json"]

GRID = (21, 15, 26)
N = GRID[0] * GRID[1] * GRID[2]
DIM, FFN_DIM, HEADS, TXT = 3072, 14336, 24, 512
Q_CHUNKS, X_CHUNKS, FFN_PIECE = 64, 3, 2048
TIMESTEPS = [1000, 757, 522]
ENV = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN")}


def plog(msg):
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    with open(PROGRESS, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


# ----------------------------------------------------------------------------- index
def cmd_index(a):
    d = RES / "index"
    d.mkdir(parents=True, exist_ok=True)
    rep = {}
    for p in [TF] + TE:
        h, base, meta = H.header(p)
        rows = sorted(((k, v["dtype"], v["shape"], v["data_offsets"]) for k, v in h.items()), key=lambda r: r[3][0])
        (d / (p.replace("/", "__") + ".tsv")).write_text(
            "name\tdtype\tshape\tstart\tend\n" + "".join(f"{k}\t{t}\t{s}\t{o[0]}\t{o[1]}\n" for k, t, s, o in rows))
        dts = {}
        for _, t, s, o in rows:
            dts[t] = dts.get(t, 0) + o[1] - o[0]
        rep[p] = dict(n_tensors=len(rows), header_bytes=base, data_bytes=rows[-1][3][1], dtype_bytes=dts, metadata=meta)
        print(f"{p}: {len(rows)} tensors, header {base} B, data {rows[-1][3][1] / 1e9:.3f} GB, dtypes {dts}")
    # transformer key check vs diffusers WanTransformer3DModel
    import torch
    from diffusers.models.transformers.transformer_wan import WanTransformer3DModel
    cfg = json.loads(H.get_whole("transformer/config.json"))
    import inspect
    sig = set(inspect.signature(WanTransformer3DModel.__init__).parameters)
    with torch.device("meta"):
        m = WanTransformer3DModel(**{k: v for k, v in cfg.items() if not k.startswith("_") and k in sig})
    ref = {k: list(v.shape) for k, v in m.state_dict().items()}
    h, _, _ = H.header(TF)
    got = {k: v["shape"] for k, v in h.items()}
    missing = sorted(set(ref) - set(got))
    extra = sorted(set(got) - set(ref))
    shape_mismatch = sorted(k for k in set(ref) & set(got) if ref[k] != got[k])
    ignored_cfg = sorted(k for k in cfg if not k.startswith("_") and k not in sig)
    per_block = sorted({k.split(".", 2)[2] for k in got if k.startswith("blocks.")})
    blk_bytes = [sum(h[k]["data_offsets"][1] - h[k]["data_offsets"][0] for k in h if k.startswith(f"blocks.{i}."))
                 for i in range(cfg["num_layers"])]
    dtypes_nonblock = {k: h[k]["dtype"] for k in got if not k.startswith("blocks.")}
    rep["transformer_key_check"] = dict(config=cfg, config_keys_not_in_installed_diffusers=ignored_cfg,
                                        n_ref=len(ref), n_file=len(got), missing=missing, extra=extra,
                                        shape_mismatch=shape_mismatch, per_block_keys=per_block,
                                        block_bytes_min_max=[min(blk_bytes), max(blk_bytes)],
                                        block_dtypes=sorted({h[k]["dtype"] for k in got if k.startswith("blocks.")}),
                                        nonblock=dict((k, [h[k]["dtype"], h[k]["shape"]]) for k in sorted(dtypes_nonblock)))
    (d / "index_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["transformer_key_check"], indent=1))


def cmd_smallfiles(a):
    for p in SMALL:
        dst = STAGE / p
        if dst.exists():
            print(f"have {p}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        data = H.get_whole(p)
        dst.write_bytes(data)
        print(f"saved {p} {len(data)} B")


# ----------------------------------------------------------------------------- small parts
def nonblock_names():
    h, _, _ = H.header(TF)
    return sorted(k for k in h if not k.startswith("blocks."))


def cmd_parts(a):
    import torch
    from safetensors.torch import save_file
    out = STAGE / "small_parts.safetensors"
    names = nonblock_names()
    t, nb, dt = H.fetch_tensors(TF, names)
    sd = {k: v.float().contiguous() for k, v in t.items()}
    save_file(sd, str(out), metadata={"source": H.REPO + TF, "dtype_note": "fp32 copy of the checkpoint tensors"})
    plog(f"parts: {len(sd)} tensors {nb / 1e6:.1f} MB fetched in {dt:.1f}s -> {out}")
    import wan22_parts as P
    print(json.dumps(P.strict_load_report(str(out)), indent=1))


def cmd_rope(a):
    import torch
    from wan_probe import rope_tables_half, stock_rope
    cos, sin = rope_tables_half(stock_rope(*GRID))
    assert cos.shape == (N, 128)
    np.save(STAGE / "rope_cos.npy", cos.numpy().astype(np.float32))
    np.save(STAGE / "rope_sin.npy", sin.numpy().astype(np.float32))
    print("rope", cos.shape, float(cos.abs().max()), float(sin.abs().max()))


# ----------------------------------------------------------------------------- blocks
def block_names(i):
    h, _, _ = H.header(TF)
    return sorted(k for k in h if k.startswith(f"blocks.{i}."))


def fetch_block(i):
    import torch
    t, nb, dt = H.fetch_tensors(TF, block_names(i))
    sd = {k.split(".", 2)[2]: v.float() for k, v in t.items()}
    return sd, nb, dt


def build_block(sd):
    from wan_probe import WanBlockANE
    m = WanBlockANE(DIM, FFN_DIM, HEADS, eps=1e-6, cross_attn_norm=True, q_chunks=Q_CHUNKS, x_chunks=X_CHUNKS,
                    variant="ffsplit")
    m.load_state_dict(sd, strict=True)
    assert m.ffn.piece == FFN_PIECE, m.ffn.piece
    return m.to_half_split().eval()


def cmd_convert(a):
    """(child) fetch block a.block, convert to a compiled .mlmodelc in a.out (BlockXX.mlmodelc)."""
    import torch
    import coremltools as ct
    import coremltools.optimize.coreml as cto
    import wan_probe
    torch.set_grad_enabled(False)
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    name = f"Block{a.block:02d}"
    sd, nb, dt = fetch_block(a.block)
    wmax = max(float(v.abs().max()) for v in sd.values())
    wmax_lin = max(float(v.abs().max()) for k, v in sd.items() if k.endswith("weight") and v.ndim == 2)
    info = dict(block=a.block, fetch_bytes=nb, fetch_s=round(dt, 1), max_abs_weight=wmax, max_abs_linear_weight=wmax_lin)
    print(f"[convert] {name} fetched {nb / 1e6:.1f} MB in {dt:.1f}s, max|w| {wmax:.4g} (linear {wmax_lin:.4g})", flush=True)
    m = build_block(sd)
    del sd
    wan_probe.SPLIT_MAX = 0
    g = torch.Generator().manual_seed(0)
    ex = (torch.randn(1, N, DIM, generator=g), torch.randn(1, TXT, DIM, generator=g) * 0.1,
          torch.randn(1, 6, DIM, generator=g) * 0.1, torch.ones(N, 128), torch.zeros(N, 128))
    names = ["hidden", "text", "mod", "rope_cos", "rope_sin"]
    t0 = time.time()
    tr = torch.jit.trace(m, ex, strict=False)
    del m
    ml = ct.convert(tr, inputs=[ct.TensorType(name=k, shape=t.shape) for k, t in zip(names, ex)],
                    outputs=[ct.TensorType(name="hidden_out")], minimum_deployment_target=ct.target.iOS18,
                    compute_precision=ct.precision.FLOAT16, convert_to="mlprogram", skip_model_load=True)
    del tr
    ml = cto.linear_quantize_weights(ml, config=cto.OptimizationConfig(
        op_type_configs={"linear": cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8")}))
    pkg = d / f"{name}.mlpackage"
    if pkg.exists():
        shutil.rmtree(pkg)
    ml.save(str(pkg))
    del ml
    tmp = d / f"_compile_{name}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(tmp)], check=True, stdout=subprocess.DEVNULL)
    shutil.rmtree(pkg)
    dst = d / f"{name}.mlmodelc"
    if dst.exists():
        shutil.rmtree(dst)
    (tmp / f"{name}.mlmodelc").rename(dst)
    tmp.rmdir()
    info["convert_s"] = round(time.time() - t0, 1)
    (d / f"{name}.convert.json").write_text(json.dumps(info, indent=1))
    print(f"[convert] done {json.dumps(info)}", flush=True)


def run_runner(mc, log, inputs=None, out=None, predict=0, limit=25 * 60):
    from wan_probe import watched
    cmd = [RUNNER, mc, "--predict", predict] + (["--inputs", inputs] if inputs else []) + (["--out", out] if out else [])
    st, wall, pk = watched(cmd, log, limit)
    txt = Path(log).read_text().rsplit("$ " + str(RUNNER), 1)[-1]
    return st, wall, pk, txt


def parse_runner(txt):
    import re
    r = {}
    for key, pat in [("first_load_s", r"first load ([\d.]+)s"), ("second_load_s", r"second load ([\d.]+)s"),
                     ("predict_median_ms", r"predict median ([\d.]+) ms"), ("warmup_ms", r"warm-up prediction ([\d.]+) ms"),
                     ("ane_ops_pct", r"ANE\s+ops=\s*\d+ \(\s*([\d.]+)%\)"), ("ane_cost_pct", r"ANE\s+ops=.*est.cost=\s*([\d.]+)%"),
                     ("ops_total", r"ops total (\d+)"), ("final_peak_rss_mb", r"final peakRSS ([\d.]+) MB")]:
        m = re.findall(pat, txt)
        if m:
            r[key] = float(m[-1])
    m = re.search(r"predict runs ms: (.*)", txt)
    if m:
        r["predict_runs_ms"] = m.group(1).strip()
    r["non_ane"] = re.findall(r"^\s+on (CPU|GPU|none): (.*)$", txt, re.M)
    e = re.findall(r"ERROR: (.*)", txt)
    if e:
        r["error"] = e[-1][:500]
    return r


def caffeinated():
    return os.environ.get("WAN22_CAFFEINATED") == "1"


def convert_watched(i, log, limit=20 * 60):
    from wan_probe import watched
    return watched([PY, HERE / "convert_wan22_split.py", "convert", "--block", i, "--out", STAGE], log, limit)


def loads_ok(i):
    mc = STAGE / f"Block{i:02d}.mlmodelc"
    return (mc / "model.mil").exists() and (mc / "weights" / "weight.bin").exists() and (STAGE / f"Block{i:02d}.convert.json").exists()


def cmd_blocks(a):
    from wan_probe import free_gb, du_mb
    LOGS.mkdir(parents=True, exist_ok=True)
    kills = 0
    for i in range(a.start, a.end + 1):
        name = f"Block{i:02d}"
        if loads_ok(i):
            plog(f"{name}: exists, skipped")
            continue
        fg = free_gb()
        if fg < 12:
            plog(f"STOP: disk free {fg} GB < 12 GB before {name}")
            sys.exit(2)
        for attempt in (1, 2):
            st, wall, pk = convert_watched(i, LOGS / f"convert_{name}.log")
            if st == "ok" and loads_ok(i):
                info = json.loads((STAGE / f"{name}.convert.json").read_text())
                info.update(wall_s=round(wall, 1), mlmodelc_mb=du_mb(STAGE / f"{name}.mlmodelc"), attempt=attempt,
                            watch=pk, disk_free_gb_before=fg)
                (STAGE / f"{name}.convert.json").write_text(json.dumps(info, indent=1))
                plog(f"{name}: ok fetch {info['fetch_s']}s {info['fetch_bytes'] / 1e6:.1f} MB, convert {info['convert_s']}s, "
                     f"wall {info['wall_s']}s, {info['mlmodelc_mb']} MB, max|w| {info['max_abs_weight']:.4g}, "
                     f"peak RSS {pk['peak_tree_rss_gb']} GB, min avail {pk['min_avail_gb']} GB")
                break
            plog(f"{name}: attempt {attempt} {st} (wall {wall:.0f}s, {pk})")
            for p in (STAGE / f"{name}.mlpackage", STAGE / f"_compile_{name}"):
                if p.exists():
                    shutil.rmtree(p)
            if not st.startswith("killed: memory") or attempt == 2:
                plog(f"STOP at {name}: {st}")
                sys.exit(3)
            kills += 1
            time.sleep(60)
    plog(f"blocks {a.start}..{a.end} done")


def cmd_loadcheck(a):
    LOGS.mkdir(parents=True, exist_ok=True)
    mc = STAGE / f"Block{a.block:02d}.mlmodelc"
    st, wall, pk, txt = run_runner(mc, LOGS / f"loadcheck_Block{a.block:02d}.log", predict=0)
    r = parse_runner(txt)
    r.update(status=st, wall_s=round(wall, 1), watch=pk, block=a.block)
    (RES / f"loadcheck_Block{a.block:02d}.json").write_text(json.dumps(r, indent=1))
    plog(f"loadcheck Block{a.block:02d}: {json.dumps(r)}")


def cmd_meta(a):
    cv = {}
    for i in range(30):
        p = STAGE / f"Block{i:02d}.convert.json"
        if p.exists():
            cv[i] = json.loads(p.read_text())
    meta = dict(
        model="FastWan2.2 TI2V-5B (3-step DMD distilled), denoiser split per transformer block",
        source_repo="https://huggingface.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers",
        source_files=[TF] + TE + SMALL, date=time.strftime("%Y-%m-%d"),
        frames=81, height=480, width=832, latent=[1, 48, 21, 30, 52], vae_stride=[4, 16, 16], patch=[1, 2, 2],
        token_grid=list(GRID), n_tokens=N, text_tokens=TXT, dim=DIM, heads=HEADS, head_dim=128, ffn_dim=FFN_DIM,
        num_blocks=30, eps=1e-6,
        stage_inputs=dict(hidden=[1, N, DIM], text=[1, TXT, DIM], mod=[1, 6, DIM], rope_cos=[N, 128], rope_sin=[N, 128]),
        stage_output=dict(hidden_out=[1, N, DIM]),
        q_chunks=Q_CHUNKS, q_chunk_len=math.ceil(N / Q_CHUNKS), cross_attn_chunks=X_CHUNKS, ffn_piece=FFN_PIECE,
        rope="half-split layout [real|imag], q/k rows permuted in the stage weights; rope_cos/sin.npy fp32 [N,128]",
        precision="fp16 compute, int8 linear_symmetric per-channel weights on linear ops, iOS18 mlprogram",
        timesteps=TIMESTEPS, cfg=False, flow_shift=5.0,
        small_parts="small_parts.safetensors (fp32): condition_embedder.*, patch_embedding.*, scale_shift_table, proj_out.*; "
                    "use tools/ane_probe/scripts/wan22_parts.py",
        blocks={f"Block{i:02d}": cv[i] for i in sorted(cv)},
    )
    (STAGE / "meta.json").write_text(json.dumps(meta, indent=1))
    print("meta written", len(cv), "blocks")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("index", "smallfiles", "parts", "rope", "meta"):
        sp.add_parser(n)
    c = sp.add_parser("convert")
    c.add_argument("--block", type=int, required=True)
    c.add_argument("--out", required=True)
    c = sp.add_parser("blocks")
    c.add_argument("--from", dest="start", type=int, default=1)
    c.add_argument("--to", dest="end", type=int, default=29)
    c = sp.add_parser("loadcheck")
    c.add_argument("--block", type=int, required=True)
    a = ap.parse_args()
    STAGE.mkdir(parents=True, exist_ok=True)
    {"index": cmd_index, "smallfiles": cmd_smallfiles, "parts": cmd_parts, "rope": cmd_rope, "convert": cmd_convert,
     "blocks": cmd_blocks, "loadcheck": cmd_loadcheck, "meta": cmd_meta}[a.cmd](a)


if __name__ == "__main__":
    main()
