#!/usr/bin/env python3
"""Phase 1b for FastWan2.2 TI2V-5B on the ANE: compact-text cross-attention + norm guards (wan22_block.py),
block-0 re-validation, and one resumable pass over blocks 0..29 that builds the torch fp32 reference chain
(stock formulation, full 512-row text) and converts each block stage.

Usage (python = sd35m-env/bin/python; every heavy step is its own process under the watchdog):
  wan22_phase1b.py exact                      (child) torch fp32 exactness of A (compact text) and B (guards)
                                              -> results/wan22_mac/phase1b/exact.json
  wan22_phase1b.py b0data                     (child) block-0 inputs for the new stage (+ gate variants) and
                                              torch fp32 references -> phase1b/block0/
  wan22_phase1b.py convert --block I --guards 1|0 --out DIR [--weights F] [--unused-bias -1e4]
                                              (child) convert one block stage -> DIR/BlockII.mlmodelc
  wan22_phase1b.py b0ab [--unused-bias -1e4]  block 0 guards on (-> stage folder) vs off (-> phase1b/block0/noguard),
                                              ANE runs on real inputs + gate variants -> phase1b/block0/ab.json
  wan22_phase1b.py chainref --block I         (child) reference step i (+ raw weights temp file for convert)
  wan22_phase1b.py chain [--from 0 --to 29]   resumable pass: chainref + convert per block, progress.log
  wan22_phase1b.py head                       (child) head output (velocity) and x0 for t=1000 from the chain
  wan22_phase1b.py loadcheck --block I        ANE load + placement of a converted stage
  wan22_phase1b.py meta                       stage meta.json for the new interface
"""
import argparse, copy, json, math, os, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import convert_wan22_split as C  # noqa: E402
import wan22_http as H  # noqa: E402

P1 = C.RES / "phase1b"
B0 = P1 / "block0"
CH = P1 / "chain"
TMPW = CH / "tmp_block_weights.safetensors"
NAMES2 = ["hidden", "text", "text_bias", "mod", "rope_cos", "rope_sin"]
CKPT = {0, 1, 9, 10, 19, 20, 28, 29}
S = 256


def rel(a, b):
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    return float((a - b).norm() / b.norm())


def mx(t):
    return float(t.detach().abs().max())


def parts():
    import wan22_parts as P
    return P.WanParts.from_file(str(C.STAGE / "small_parts.safetensors"))


def real_inputs(prompt="p0", t=1000.0):
    """Seed-42 latent, projected text (512 rows), compact text/bias, mod, rope (all fp32)."""
    import wan22_parts as P
    pt = parts()
    g = torch.Generator().manual_seed(42)
    lat = torch.randn(1, 48, 21, 30, 52, generator=g)
    emb = torch.from_numpy(np.load(C.RES / "embeds" / f"{prompt}.npy"))[None]
    L = json.loads((C.RES / "embeds" / "tokens.json").read_text())[prompt]["tokens"]
    with torch.no_grad():
        text512 = pt.text(emb)
        mod, shift, scale, _ = pt.time(t)
        hidden = pt.patchify(lat)
    text, bias = P.compact_text(text512, L, S)
    return dict(latent=lat, hidden=hidden, text512=text512, text=text, text_bias=bias, mod=mod, shift=shift,
                scale=scale, L=L, rope_cos=torch.from_numpy(np.load(C.STAGE / "rope_cos.npy")),
                rope_sin=torch.from_numpy(np.load(C.STAGE / "rope_sin.npy")))


def load_sd(i, weights=None):
    if weights and Path(weights).exists():
        from safetensors.torch import load_file
        sd = load_file(str(weights))
        return {k: v.float() for k, v in sd.items()}, 0, 0.0
    return C.fetch_block(i)


def build2(sd, rms_guard=True, ln_guard=True):
    from wan22_block import WanBlockANE2
    m = WanBlockANE2(C.DIM, C.FFN_DIM, C.HEADS, eps=1e-6, q_chunks=C.Q_CHUNKS, n_tokens=C.N,
                     rms_guard=rms_guard, ln_guard=ln_guard)
    m.load_state_dict(sd, strict=True)
    assert m.ffn.piece == C.FFN_PIECE
    return m.to_half_split().eval()


# ----------------------------------------------------------------------------- A/B exactness (torch)
@torch.no_grad()
def cmd_exact(a):
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock
    from wan_probe import rope_tables_half, stock_rope
    import wan22_parts as P
    torch.set_grad_enabled(False)
    P1.mkdir(parents=True, exist_ok=True)
    sd, _, _ = C.fetch_block(0)
    stock = WanTransformerBlock(C.DIM, C.FFN_DIM, C.HEADS, qk_norm="rms_norm_across_heads", cross_attn_norm=True,
                                eps=1e-6).eval()
    stock.load_state_dict(sd, strict=True)
    m = build2(sd, True, True)
    del sd
    xc_full = m.x_chunks
    res = dict(x_chunks=xc_full, xattn_chunk_score_mb=C.HEADS * math.ceil(C.N / xc_full) * S * 2 / 1e6)
    T, Hh, Ww = 3, 8, 8
    fr = stock_rope(T, Hh, Ww)
    cs, sn = rope_tables_half(fr)
    flags = {"guards_off": (False, False), "guards_on": (True, True), "rms_guard_only": (True, False),
             "ln_guard_only": (False, True)}
    X = {p: real_inputs(p) for p in ("p0", "p1")}
    for prompt, x in X.items():
        g = torch.Generator().manual_seed(1)
        hs = torch.randn(1, T * Hh * Ww, C.DIM, generator=g) * x["hidden"].std()
        ref = stock(hs, x["text512"], x["mod"], fr)
        r = dict(L=x["L"])
        m.q_chunks, m.x_chunks = 5, 2
        for nm, (rg, lg) in flags.items():
            m.rms_guard, m.ln_guard = rg, lg
            r[f"{nm}_compact_vs_stock512_3x8x8"] = rel(m(hs, x["text"], x["text_bias"], x["mod"], cs, sn), ref)
        t100, b100 = P.compact_text(x["text512"], x["L"], S, unused_bias=-100.0)
        m.rms_guard, m.ln_guard = True, True
        r["guards_on_compact_bias-100_vs_stock512_3x8x8"] = rel(m(hs, t100, b100, x["mod"], cs, sn), ref)
        res[prompt] = r
        print(prompt, json.dumps(r), flush=True)
    del stock
    # full N = 8190, real hidden: old WanBlockANE with full 512-row text (= stock to 1.7e-7) vs new
    m.q_chunks, m.x_chunks = C.Q_CHUNKS, xc_full
    sd, _, _ = C.fetch_block(0)
    old = C.build_block(sd)
    del sd
    for prompt, x in X.items():
        reff = old(x["hidden"], x["text512"], x["mod"], x["rope_cos"], x["rope_sin"])
        for nm in ("guards_off", "guards_on"):
            m.rms_guard, m.ln_guard = flags[nm]
            res[prompt][f"{nm}_compact_vs_full512_N8190"] = rel(m(x["hidden"], x["text"], x["text_bias"], x["mod"],
                                                                   x["rope_cos"], x["rope_sin"]), reff)
        print(prompt, json.dumps(res[prompt]), flush=True)
    (P1 / "exact.json").write_text(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------- block 0 data + A/B on ANE
GATES = {"attn1_off": [2], "ffn_off": [5], "attn1_ffn_off": [2, 5]}


def write_inputs(d, x, src=None):
    (d / "inputs").mkdir(parents=True, exist_ok=True)
    for k in NAMES2:
        p = d / "inputs" / f"{k}.bin"
        if src is not None and k != "mod":
            if p.exists() or p.is_symlink():
                p.unlink()
            p.symlink_to(src / "inputs" / f"{k}.bin")
        else:
            x[k].float().contiguous().numpy().tofile(p)


@torch.no_grad()
def cmd_b0data(a):
    torch.set_grad_enabled(False)
    x = real_inputs("p0")
    write_inputs(B0, x)
    sd, _, _ = C.fetch_block(0)
    old = C.build_block(sd)        # stock formulation (exact to diffusers), full 512-row text
    tab = old.scale_shift_table.detach().clone()
    del sd
    old(x["hidden"], x["text512"], x["mod"], x["rope_cos"], x["rope_sin"]).numpy().astype(np.float32).tofile(B0 / "ref_fp32.bin")
    for name, ks in GATES.items():
        d = B0 / "gates" / name
        mod = x["mod"].clone()
        for k in ks:
            mod[:, k] = -tab[:, k].half().float()
        write_inputs(d, dict(x, mod=mod), src=B0)
        old(x["hidden"], x["text512"], mod, x["rope_cos"], x["rope_sin"]).numpy().astype(np.float32).tofile(d / "ref_fp32.bin")
        print("b0data", name, flush=True)
    print("b0data done L =", x["L"], flush=True)


def cmd_convert(a):
    import coremltools as ct
    import coremltools.optimize.coreml as cto
    import wan_probe
    torch.set_grad_enabled(False)
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    name = f"Block{a.block:02d}"
    t0 = time.time()
    sd, nb, dt = load_sd(a.block, a.weights)
    info = dict(block=a.block, fetch_bytes=nb, fetch_s=round(dt, 1), weights_from=("temp file" if nb == 0 else "http"),
                load_s=round(time.time() - t0, 1), max_abs_weight=max(mx(v) for v in sd.values()),
                max_abs_linear_weight=max(mx(v) for k, v in sd.items() if k.endswith("weight") and v.ndim == 2),
                guards=bool(a.guards), unused_bias=a.unused_bias)
    m = build2(sd, bool(a.guards), bool(a.guards))
    del sd
    info["x_chunks"] = m.x_chunks
    wan_probe.SPLIT_MAX = 0
    g = torch.Generator().manual_seed(0)
    tb = torch.full((1, 1, 1, S), float(a.unused_bias))
    tb[..., :20] = 0
    ex = (torch.randn(1, C.N, C.DIM, generator=g), torch.randn(1, S, C.DIM, generator=g) * 0.03, tb,
          torch.randn(1, 6, C.DIM, generator=g) * 0.1, torch.ones(C.N, 128), torch.zeros(C.N, 128))
    t0 = time.time()
    tr = torch.jit.trace(m, ex, strict=False)
    del m
    ml = ct.convert(tr, inputs=[ct.TensorType(name=k, shape=t.shape) for k, t in zip(NAMES2, ex)],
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


def ane_compare(mc, d, log, predict):
    out_bin = d / "out_ane.bin"
    st, wall, pk, txt = C.run_runner(mc, log, inputs=d / "inputs", out=out_bin, predict=predict)
    r = dict(status=st, wall_s=round(wall, 1), **pk, **C.parse_runner(txt))
    if out_bin.exists():
        y = np.fromfile(out_bin, dtype=np.float32).astype(np.float64)
        ref = np.fromfile(d / "ref_fp32.bin", dtype=np.float32).astype(np.float64)
        x = np.fromfile(B0 / "inputs" / "hidden.bin", dtype=np.float32).astype(np.float64)
        ok = np.isfinite(y)
        e = np.where(ok, y - ref, 0)
        r.update(nonfinite=int((~ok).sum()), rel=float(np.linalg.norm(e) / np.linalg.norm(ref)),
                 rel_of_block_delta=float(np.linalg.norm(e) / np.linalg.norm(ref - x)), err_norm=float(np.linalg.norm(e)),
                 maxabs_err=float(np.abs(e).max()))
        ye, re_ = y.reshape(C.N, C.DIM), ref.reshape(C.N, C.DIM)
        keep = np.ones(C.DIM, bool)
        keep[1938] = False
        r["rel_excl_ch1938"] = float(np.linalg.norm((ye - re_)[:, keep]) / np.linalg.norm(re_[:, keep]))
        out_bin.unlink()
    return r


def cmd_b0ab(a):
    from wan_probe import watched, du_mb
    log = B0 / "log.txt"
    B0.mkdir(parents=True, exist_ok=True)
    if not (B0 / "gates" / "attn1_ffn_off" / "ref_fp32.bin").exists():
        st, wall, pk = watched([C.PY, "-u", HERE / "wan22_phase1b.py", "b0data"], log, 30 * 60)
        C.plog(f"1b block0 data: {st} {wall:.0f}s {pk}")
        if st != "ok":
            sys.exit(1)
    res = {}
    for tag, guards, out in (("guards_on", 1, C.STAGE), ("guards_off", 0, B0 / "noguard")):
        mc = Path(out) / "Block00.mlmodelc"
        cj = Path(out) / "Block00.convert.json"
        prev = json.loads(cj.read_text()) if cj.exists() else {}
        if not (mc.exists() and prev.get("guards") == bool(guards) and prev.get("unused_bias") == a.unused_bias):
            for attempt in (1, 2):
                st, wall, pk = watched([C.PY, "-u", HERE / "wan22_phase1b.py", "convert", "--block", 0, "--guards", guards,
                                        "--out", out, "--unused-bias", a.unused_bias], log, 20 * 60)
                C.plog(f"1b block0 convert {tag} attempt {attempt}: {st} {wall:.0f}s {pk}")
                if st == "ok":
                    break
                if not st.startswith("killed: memory") or attempt == 2:
                    sys.exit(1)
                time.sleep(60)
        r = dict(convert=json.loads(cj.read_text()), mlmodelc_mb=du_mb(mc))
        r["main"] = ane_compare(mc, B0, log, 5)
        for g in GATES:
            r[g] = ane_compare(mc, B0 / "gates" / g, log, 0)
        res[tag] = r
        C.plog(f"1b block0 {tag}: " + json.dumps({k: (v if k in ("mlmodelc_mb",) else
                                                     {kk: v[kk] for kk in ("rel", "rel_of_block_delta", "err_norm", "nonfinite",
                                                                           "predict_median_ms", "ane_ops_pct", "non_ane")
                                                      if kk in v}) for k, v in r.items() if k != "convert"}))
    (B0 / f"ab_bias{int(a.unused_bias)}.json").write_text(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------- reference chain
@torch.no_grad()
def instrumented(m, hidden, text, mod, cos, sin):
    """Stock formulation (full text, no guards; == diffusers block to ~1e-7) with statistics."""
    from wan_probe import rot_half
    s = {}
    e = m.scale_shift_table + mod
    shift, scale, gate, c_shift, c_scale, c_gate = (e[:, i:i + 1] for i in range(6))

    def sumsq(t, tag):
        s[f"sumsq.{tag}"] = float((t * t).sum(-1).max())

    sumsq(hidden, "norm1_in")
    sumsq(hidden - hidden.mean(-1, keepdim=True), "norm1_in_centered")
    n = F.layer_norm(hidden, (m.dim,), eps=m.eps) * (1 + scale) + shift

    def attn(a, x, ctx, tag, rope, nch):
        ql, kl, v = a.to_q(x), a.to_k(ctx), a.to_v(ctx)
        s[f"lin.{tag}.to_q"], s[f"lin.{tag}.to_k"], s[f"lin.{tag}.to_v"] = mx(ql), mx(kl), mx(v)
        sumsq(ql, f"{tag}.norm_q_in")
        sumsq(kl, f"{tag}.norm_k_in")
        q, k = a.heads_first(a.norm_q(ql)), a.heads_first(a.norm_k(kl))
        v = a.heads_first(v)
        if rope:
            q, k = rot_half(q, cos, sin), rot_half(k, cos, sin)
        q = q * q.shape[-1] ** -0.5
        kt = k.transpose(-1, -2)
        size = math.ceil(q.shape[2] / nch)
        o = torch.cat([torch.matmul(torch.softmax(torch.matmul(qc, kt), -1), v) for qc in q.split(size, 2)], 2)
        y = a.to_out[0](o.transpose(1, 2).flatten(2, 3))
        s[f"lin.{tag}.to_out"] = mx(y)
        return y

    hidden = hidden + attn(m.attn1, n, n, "attn1", True, m.q_chunks) * gate
    sumsq(hidden, "norm2_in")
    sumsq(hidden - hidden.mean(-1, keepdim=True), "norm2_in_centered")
    s["hidden_after_attn1"] = mx(hidden)
    hidden = hidden + attn(m.attn2, m.norm2(hidden), text, "attn2", False, 3)
    sumsq(hidden, "norm3_in")
    sumsq(hidden - hidden.mean(-1, keepdim=True), "norm3_in_centered")
    s["hidden_after_attn2"] = mx(hidden)
    n = F.layer_norm(hidden, (m.dim,), eps=m.eps) * (1 + c_scale) + c_shift
    f = m.ffn
    w1, b1, w2, b2 = f.net[0].proj.weight, f.net[0].proj.bias, f.net[2].weight, f.net[2].bias
    y, p1, p2, run = None, 0.0, 0.0, 0.0
    for i in range(0, w1.shape[0], f.piece):
        sl = slice(i, i + f.piece)
        h1 = F.linear(n, w1[sl], b1[sl])
        t = F.linear(F.gelu(h1, approximate="tanh"), w2[:, sl], b2 if i == 0 else None)
        y = t if y is None else y + t
        p1, p2, run = max(p1, mx(h1)), max(p2, mx(t)), max(run, mx(y))
    s["lin.ffn.proj"], s["lin.ffn.piece_out"], s["lin.ffn.partial_sum"] = p1, p2, run
    out = hidden + y * c_gate
    return out, s


def hidden_stats(h):
    h2 = h[0]
    ch_e = (h2.double() ** 2).sum(0)
    top = int(ch_e.argmax())
    return dict(maxabs=mx(h2), rms=float(h2.pow(2).mean().sqrt()), top_channel=top,
                top_channel_energy_share=float(ch_e[top] / ch_e.sum()), top_channel_maxabs=mx(h2[:, top]))


@torch.no_grad()
def cmd_chainref(a):
    from safetensors.torch import save_file
    torch.set_grad_enabled(False)
    i = a.block
    CH.mkdir(parents=True, exist_ok=True)
    x = real_inputs("p0")
    if i == 0:
        hid = x["hidden"]
    else:
        hid = torch.from_numpy(np.fromfile(CH / f"hidden_cur_{i - 1:02d}.bin", dtype=np.float32).reshape(1, C.N, C.DIM))
    t0 = time.time()
    raw, nb, dt = H.fetch_tensors(C.TF, C.block_names(i))
    raw = {k.split(".", 2)[2]: v.contiguous() for k, v in raw.items()}
    save_file(raw, str(TMPW) + ".part")
    os.replace(str(TMPW) + ".part", TMPW)
    sd = {k: v.float() for k, v in raw.items()}
    del raw
    wmax = max(mx(v) for v in sd.values())
    m = C.build_block(sd)
    del sd
    tc = time.time()
    out, st = instrumented(m, hid, x["text512"], x["mod"], x["rope_cos"], x["rope_sin"])
    rec = dict(block=i, fetch_bytes=nb, fetch_s=round(dt, 1), ref_s=round(time.time() - tc, 1), max_abs_weight=wmax,
               finite=bool(torch.isfinite(out).all()), **{f"out.{k}": v for k, v in hidden_stats(out).items()}, **st)
    out.numpy().astype(np.float32).tofile(CH / f"hidden_cur_{i:02d}.bin.part")
    os.replace(CH / f"hidden_cur_{i:02d}.bin.part", CH / f"hidden_cur_{i:02d}.bin")
    if i in CKPT:
        fits16 = rec["out.maxabs"] < 30000
        np.save(CH / f"hidden_ref_after_{i:02d}.npy", out[0].numpy().astype(np.float16 if fits16 else np.float32))
        rec["ckpt_dtype"] = "fp16" if fits16 else "fp32"
    (CH / f"stats_{i:02d}.json").write_text(json.dumps(rec, indent=1))
    old = CH / f"hidden_cur_{i - 2:02d}.bin"
    if old.exists():
        old.unlink()
    print(f"[chainref] {json.dumps(rec)}", flush=True)


@torch.no_grad()
def cmd_head(a):
    x = real_inputs("p0")
    pt = parts()
    hid = torch.from_numpy(np.fromfile(CH / "hidden_cur_29.bin", dtype=np.float32).reshape(1, C.N, C.DIM))
    vel = pt.head(hid, x["shift"], x["scale"], (21, 30, 52))
    sigma = 1000.0 / 1000.0      # flow matching: sigma = t / 1000 at t = 1000
    x0 = x["latent"] - sigma * vel
    np.save(CH / "velocity_t1000.npy", vel.numpy().astype(np.float32))
    np.save(CH / "x0_pred_t1000.npy", x0.numpy().astype(np.float32))
    np.save(CH / "latent_noise_seed42.npy", x["latent"].numpy().astype(np.float32))
    r = dict(velocity_shape=list(vel.shape), velocity_rms=float(vel.pow(2).mean().sqrt()), velocity_maxabs=mx(vel),
             x0_rms=float(x0.pow(2).mean().sqrt()), x0_maxabs=mx(x0), finite=bool(torch.isfinite(vel).all()),
             x0_channel_mean_range=[float(x0.mean((0, 2, 3, 4)).min()), float(x0.mean((0, 2, 3, 4)).max())],
             sigma=sigma, note="x0 = x_t - sigma * v with sigma = t/1000 (flow matching)")
    (CH / "head.json").write_text(json.dumps(r, indent=1))
    print("[head]", json.dumps(r), flush=True)


def block_done(i):
    return C.loads_ok(i) and json.loads((C.STAGE / f"Block{i:02d}.convert.json").read_text()).get("guards") is not None


def run_retry(cmd, log, limit, tag):
    from wan_probe import watched
    for attempt in (1, 2):
        st, wall, pk = watched(cmd, log, limit)
        if st == "ok":
            return st, wall, pk, attempt
        C.plog(f"{tag}: attempt {attempt} {st} (wall {wall:.0f}s, {pk})")
        if not st.startswith("killed: memory") or attempt == 2:
            C.plog(f"STOP at {tag}: {st}")
            sys.exit(3)
        time.sleep(60)


def cmd_chain(a):
    from wan_probe import free_gb, du_mb
    CH.mkdir(parents=True, exist_ok=True)
    LOG = C.LOGS / "chain"
    LOG.mkdir(parents=True, exist_ok=True)
    dec = json.loads((B0 / "decision.json").read_text())
    guards, ub = int(dec["guards"]), float(dec["unused_bias"])
    for i in range(a.start, a.end + 1):
        name = f"Block{i:02d}"
        fg = free_gb()
        if fg < 12:
            C.plog(f"STOP: disk free {fg} GB < 12 GB before {name}")
            sys.exit(2)
        ref_ok = (CH / f"stats_{i:02d}.json").exists() and (CH / f"hidden_cur_{i:02d}.bin").exists()
        conv_ok = C.loads_ok(i) and json.loads((C.STAGE / f"{name}.convert.json").read_text()).get("guards") == bool(guards) \
            and json.loads((C.STAGE / f"{name}.convert.json").read_text()).get("unused_bias") == ub
        if ref_ok and conv_ok:
            C.plog(f"chain {name}: exists, skipped")
            continue
        if not ref_ok:
            st, wall, pk, att = run_retry([C.PY, "-u", HERE / "wan22_phase1b.py", "chainref", "--block", i],
                                          LOG / f"ref_{name}.log", 30 * 60, f"chainref {name}")
            rec = json.loads((CH / f"stats_{i:02d}.json").read_text())
            rec.update(ref_wall_s=round(wall, 1), ref_watch=pk, ref_attempt=att)
            (CH / f"stats_{i:02d}.json").write_text(json.dumps(rec, indent=1))
        if not conv_ok:
            w = [] if not TMPW.exists() else ["--weights", TMPW]
            st, wall, pk, att = run_retry([C.PY, "-u", HERE / "wan22_phase1b.py", "convert", "--block", i, "--guards", guards,
                                           "--unused-bias", ub, "--out", C.STAGE] + w, LOG / f"convert_{name}.log",
                                          20 * 60, f"convert {name}")
            info = json.loads((C.STAGE / f"{name}.convert.json").read_text())
            info.update(wall_s=round(wall, 1), mlmodelc_mb=du_mb(C.STAGE / f"{name}.mlmodelc"), attempt=att, watch=pk,
                        disk_free_gb_before=fg)
            (C.STAGE / f"{name}.convert.json").write_text(json.dumps(info, indent=1))
        if TMPW.exists():
            TMPW.unlink()
        rec = json.loads((CH / f"stats_{i:02d}.json").read_text())
        info = json.loads((C.STAGE / f"{name}.convert.json").read_text())
        lin = max(v for k, v in rec.items() if k.startswith("lin."))
        ssq = max(v for k, v in rec.items() if k.startswith("sumsq."))
        C.plog(f"chain {name}: ref {rec.get('ref_s')}s out max {rec['out.maxabs']:.4g} rms {rec['out.rms']:.4g} "
               f"top ch {rec['out.top_channel']} ({rec['out.top_channel_energy_share']:.3f}) max lin {lin:.4g} max sumsq {ssq:.4g}; "
               f"convert {info.get('convert_s')}s wall {info.get('wall_s')}s {info.get('mlmodelc_mb')} MB")
    C.plog(f"chain {a.start}..{a.end} done")


def cmd_loadcheck(a):
    mc = C.STAGE / f"Block{a.block:02d}.mlmodelc"
    st, wall, pk, txt = C.run_runner(mc, C.LOGS / f"loadcheck1b_Block{a.block:02d}.log", predict=0)
    r = C.parse_runner(txt)
    r.update(status=st, wall_s=round(wall, 1), watch=pk, block=a.block)
    (P1 / f"loadcheck_Block{a.block:02d}.json").write_text(json.dumps(r, indent=1))
    C.plog(f"1b loadcheck Block{a.block:02d}: {json.dumps(r)}")


def cmd_meta(a):
    from wan22_block import xattn_chunks
    dec = json.loads((B0 / "decision.json").read_text())
    cv = {}
    for i in range(30):
        p = C.STAGE / f"Block{i:02d}.convert.json"
        if p.exists():
            cv[f"Block{i:02d}"] = json.loads(p.read_text())
    meta = dict(
        model="FastWan2.2 TI2V-5B (3-step DMD distilled), denoiser split per transformer block (phase 1b stages)",
        source_repo="https://huggingface.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers",
        source_files=[C.TF] + C.TE + C.SMALL, date=time.strftime("%Y-%m-%d"),
        frames=81, height=480, width=832, latent=[1, 48, 21, 30, 52], vae_stride=[4, 16, 16], patch=[1, 2, 2],
        token_grid=list(C.GRID), n_tokens=C.N, dim=C.DIM, heads=C.HEADS, head_dim=128, ffn_dim=C.FFN_DIM,
        num_blocks=30, eps=1e-6,
        stage_inputs=dict(hidden=[1, C.N, C.DIM], text=[1, S, C.DIM], text_bias=[1, 1, 1, S], mod=[1, 6, C.DIM],
                          rope_cos=[C.N, 128], rope_sin=[C.N, 128]),
        stage_output=dict(hidden_out=[1, C.N, C.DIM]),
        compact_text=dict(S=S, rows="0..L-1 real projected text rows, row L = the pad row (projection of a zero umT5 "
                                    "embedding), rows L+1..S-1 zeros", L_max=S - 1,
                          text_bias=f"0 for real rows, log(512 - L) for row L, {dec['unused_bias']} for unused rows; "
                                    "added to the scaled q.k^T scores of the cross-attention",
                          builder="tools/ane_probe/scripts/wan22_parts.py compact_text()",
                          prompt_token_counts=json.loads((C.RES / "embeds" / "tokens.json").read_text()) and
                          {k: v["tokens"] for k, v in json.loads((C.RES / "embeds" / "tokens.json").read_text()).items()}),
        guards=dict(enabled=bool(dec["guards"]),
                    rms_guard="RMSNorm q/k (both attentions): y = x/8; y * rsqrt(mean(y*y) + eps/64) * w",
                    ln_guard="norm1/norm2/norm3: layer_norm(h/16, eps=eps/256), affine/modulation unchanged"),
        q_chunks=C.Q_CHUNKS, q_chunk_len=math.ceil(C.N / C.Q_CHUNKS), cross_attn_chunks=xattn_chunks(C.N),
        ffn_piece=C.FFN_PIECE,
        rope="half-split layout [real|imag], q/k rows permuted in the stage weights; rope_cos/sin.npy fp32 [N,128]",
        precision="fp16 compute, int8 linear_symmetric per-channel weights on linear ops, iOS18 mlprogram",
        timesteps=C.TIMESTEPS, cfg=False, flow_shift=5.0,
        small_parts="small_parts.safetensors (fp32): condition_embedder.*, patch_embedding.*, scale_shift_table, proj_out.*; "
                    "use tools/ane_probe/scripts/wan22_parts.py (WanParts, compact_text)",
        reference_chain="tools/ane_probe/results/wan22_mac/phase1b/chain (seed-42 latent, p0, t=1000, stock formulation)",
        blocks=cv,
    )
    (C.STAGE / "meta.json").write_text(json.dumps(meta, indent=1))
    print("meta written", len(cv), "blocks")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("exact", "b0data", "head", "meta"):
        sp.add_parser(n)
    c = sp.add_parser("convert")
    c.add_argument("--block", type=int, required=True)
    c.add_argument("--guards", type=int, default=1)
    c.add_argument("--out", required=True)
    c.add_argument("--weights")
    c.add_argument("--unused-bias", type=float, default=-1e4)
    c = sp.add_parser("b0ab")
    c.add_argument("--unused-bias", type=float, default=-1e4)
    c = sp.add_parser("chainref")
    c.add_argument("--block", type=int, required=True)
    c = sp.add_parser("chain")
    c.add_argument("--from", dest="start", type=int, default=0)
    c.add_argument("--to", dest="end", type=int, default=29)
    c = sp.add_parser("loadcheck")
    c.add_argument("--block", type=int, required=True)
    a = ap.parse_args()
    P1.mkdir(parents=True, exist_ok=True)
    {"exact": cmd_exact, "b0data": cmd_b0data, "convert": cmd_convert, "b0ab": cmd_b0ab, "chainref": cmd_chainref,
     "chain": cmd_chain, "head": cmd_head, "loadcheck": cmd_loadcheck, "meta": cmd_meta}[a.cmd](a)


if __name__ == "__main__":
    main()
