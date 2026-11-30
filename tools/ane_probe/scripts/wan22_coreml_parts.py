#!/usr/bin/env python3
"""Phase 3: the non-block parts of FastWan2.2 TI2V-5B as Core ML stages (ANE), plus their torch checks.

New stages (fp16 weights, fp16 I/O, iOS18 mlprogram), saved in coreml_wan22_5b_480x832_81f/:
  TaeDecoder.mlmodelc   one latent frame of taew2_2 with explicit memory I/O
      lat [1,48,30,52], mem_00..mem_02 [1,256,30,52], mem_10..mem_12 [1,128,60,104], mem_20..mem_22 [1,64,120,208]
      -> frames [4,3,480,832] (clamped [0,1]), mem_out_00..mem_out_22 (same shapes as the memories)
      mem_bm = the previous frame's INPUT of MemBlock m of decoder block b (zeros for latent frame 0).
  TextProj.mlmodelc     text_emb [1,256,4096] -> text [1,256,3072] = tx2(gelu_tanh(tx1(x)))
  PatchEmbed.mlmodelc   latent [21,48,30,52] (= torch latent[0].permute(1,0,2,3)) -> hidden [1,8190,3072], tokens (t,h,w)
  Head.mlmodelc         hidden [1,8190,3072], head_mod [1,2,3072] (row 0 shift, row 1 scale) -> v [21,48,30,52]
Constants (raw float32): mod_t{T}.bin [6,3072], head_t{T}.bin [2,3072], rope_cos.bin / rope_sin.bin [8190,128];
sampler.json (timesteps, sigmas).

Usage (python = sd35m-env/bin/python; heavy steps under wan22_watch.py):
  wan22_coreml_parts.py tae-torch-check            chunk-per-frame decoder == Decoder.stream (fp32), p0 final latent
  wan22_coreml_parts.py parts-torch-check          PatchEmbed / Head reformulations == WanParts (fp32)
  wan22_coreml_parts.py convert --model M          (child) M in tae, tae_unrolled, tae_chunk3, textproj, patch, head
                                                   -> STAGE/<Name>.mlmodelc (or phase3/variants/ for the variants)
  wan22_coreml_parts.py constants                  mod/head/rope .bin files + sampler.json
  wan22_coreml_parts.py check-small --model M      runner single-model mode on real data, rel L2 vs torch fp32
"""
import argparse, json, math, os, re, shutil, subprocess, sys, time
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
PY = sys.executable
LAT = (1, 48, 21, 30, 52)
FHW = (21, 30, 52)
TIMESTEPS = [1000, 757, 522]
MEM_SHAPES = {f"mem_{b}{m}": s for b, s in enumerate([(1, 256, 30, 52), (1, 128, 60, 104), (1, 64, 120, 208)])
              for m in range(3)}
# phase 2 has no p0_x0_final.npy; its p0 video was decoded from p0_run2 (identical to run1 and cold, same md5)
P2_FINAL = {"p0": P2 / "p0_run2_x0_final.npy", "p1": P2 / "p1_x0_final.npy"}
P2_STEP = {"p0": lambda k: P2 / f"p0_run2_x0_step{k}.npy", "p1": lambda k: P2 / f"p1_x0_step{k}.npy"}


def plog(msg):
    P3.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    with open(P3 / "progress.log", "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


# ============================================================================ torch modules
def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.set_grad_enabled(False)
    return torch, nn, F


def build_tae_chunk(variant="tae", clamp=True):
    """variant: tae (batched frames inside a call), tae_unrolled (frames as separate tensors), tae_chunk3
    (3 latent frames per call, unrolled)."""
    torch, nn, F = _torch()
    import wan22_taehv as TV
    dec, _ = TV.load_decoder()

    def up(x):
        return F.interpolate(x, scale_factor=2.0, mode="nearest")

    class TaeChunk(nn.Module):
        def __init__(self):
            super().__init__()
            self.d = dec

        def frame(self, lat, mems):
            """lat [1,48,h,w]; mems list of 9 (unrolled semantics). Returns (list of 4 frames [1,3,H,W], 9 new mems)."""
            d = self.d
            x = F.relu(d.conv_in(torch.tanh(lat / 3) * 3))
            out = []
            b0 = d.blocks[0]
            for m, mb in enumerate(b0.mem_blocks):
                out.append(x)
                x = mb(x, mems[m])
            x = b0.conv_out(b0.time_grow(up(x)))
            b1 = d.blocks[1]
            for m, mb in enumerate(b1.mem_blocks):
                out.append(x)
                x = mb(x, mems[3 + m])
            y = b1.time_grow(up(x))
            C = y.shape[1] // 2
            xs = [b1.conv_out(y[:, :C]), b1.conv_out(y[:, C:])]
            b2 = d.blocks[2]
            for m, mb in enumerate(b2.mem_blocks):
                past = mems[6 + m]
                nx = []
                for xi in xs:
                    nx.append(mb(xi, past))
                    past = xi
                out.append(xs[1])
                xs = nx
            fr = []
            for xi in xs:
                y = b2.time_grow(up(xi))
                C = y.shape[1] // 2
                for k in range(2):
                    z = b2.conv_out(y[:, k * C:(k + 1) * C])
                    z = F.pixel_shuffle(d.conv_out(F.relu(z)), 2)
                    fr.append(z.clamp(0, 1) if clamp else z)
            return fr, out

        def batched(self, lat, mems):
            d = self.d
            x = F.relu(d.conv_in(torch.tanh(lat / 3) * 3))
            out = []
            b0 = d.blocks[0]
            for m, mb in enumerate(b0.mem_blocks):
                out.append(x)
                x = mb(x, mems[m])
            x = b0.conv_out(b0.time_grow(up(x)))
            b1 = d.blocks[1]
            for m, mb in enumerate(b1.mem_blocks):
                out.append(x)
                x = mb(x, mems[3 + m])
            y = b1.time_grow(up(x))
            C = y.shape[1] // 2
            x = b1.conv_out(torch.cat([y[:, :C], y[:, C:]], 0))
            b2 = d.blocks[2]
            for m, mb in enumerate(b2.mem_blocks):
                past = torch.cat([mems[6 + m], x[0:1]], 0)
                out.append(x[1:2])
                x = mb(x, past)
            y = b2.time_grow(up(x))
            C = y.shape[1] // 2
            x = torch.cat([y[0:1, :C], y[0:1, C:], y[1:2, :C], y[1:2, C:]], 0)
            x = F.pixel_shuffle(d.conv_out(F.relu(b2.conv_out(x))), 2)
            return (x.clamp(0, 1) if clamp else x), out

        def forward(self, lat, m00, m01, m02, m10, m11, m12, m20, m21, m22):
            mems = [m00, m01, m02, m10, m11, m12, m20, m21, m22]
            if variant == "tae":
                fr, out = self.batched(lat, mems)
                return (fr, *out)
            if variant == "tae_unrolled":
                fr, out = self.frame(lat, mems)
                return (torch.cat(fr, 0), *out)
            # tae_chunk3: lat [3,48,h,w]
            allf = []
            for t in range(3):
                fr, mems = self.frame(lat[t:t + 1], mems)
                allf += fr
            return (torch.cat(allf, 0), *mems)

    return TaeChunk().eval(), dec


def tae_io(variant):
    nlat = 3 if variant == "tae_chunk3" else 1
    ins = [("lat", (nlat, 48, 30, 52))] + list(MEM_SHAPES.items())
    outs = ["frames"] + [k.replace("mem_", "mem_out_") for k in MEM_SHAPES]
    return ins, outs


def wscale_for(w, target=8.0):
    """Power-of-two weight pre-scale s with max|w| * s <= target. The ANE loses small products (measured: TextProj
    tx2 rel L2 1.1e-2 with raw weights, 3.4e-4 with weights x64); y = (x W^T s) / s + b is exact in fp32."""
    return float(2 ** math.floor(math.log2(target / float(w.abs().max()))))


def gelu_tanh_exp(h):
    """gelu(h, approximate='tanh') = h * sigmoid(2 z) = h / (1 + exp(-2 z)), z = sqrt(2/pi) (h + 0.044715 h^3).
    Written out because the ANE's native gelu op measured rel L2 3.2e-2 on the TextProj activations (exp form:
    1.7e-3). hc / z clamps keep fp16 finite (|z| <= 5.5 -> exp <= 6e4); the result differs from gelu_tanh by
    < 1e-4 absolute only for |h| > ~5."""
    import torch
    hc = h.clamp(-6.0, 6.0)
    z = (0.7978845608028654 * (hc + 0.044715 * hc * hc * hc)).clamp(-5.5, 5.5)
    return h / (1 + torch.exp(-2 * z))


def build_textproj(parts, exact_gelu=False):
    torch, nn, F = _torch()

    class TextProj(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1, self.b1 = nn.Parameter(parts.tx1.weight.clone()), nn.Parameter(parts.tx1.bias.clone())
            self.w2, self.b2 = nn.Parameter(parts.tx2.weight.clone()), nn.Parameter(parts.tx2.bias.clone())
            self.s1, self.s2 = wscale_for(self.w1), wscale_for(self.w2)
            self.w1.data.mul_(self.s1)
            self.w2.data.mul_(self.s2)

        def forward(self, text_emb):
            h = F.linear(text_emb, self.w1) * (1 / self.s1) + self.b1
            g = F.gelu(h, approximate="tanh") if exact_gelu else gelu_tanh_exp(h)
            return F.linear(g, self.w2) * (1 / self.s2) + self.b2

    return TextProj().eval()


def build_patch(parts):
    torch, nn, F = _torch()

    class PatchEmbed(nn.Module):
        def __init__(self):
            super().__init__()
            w = parts.patch.weight                         # [3072,48,1,2,2]
            self.s = wscale_for(w)
            self.conv = nn.Conv2d(48, 3072, 2, 2, bias=False)
            self.conv.weight.data.copy_(w[:, :, 0] * self.s)
            self.bias = nn.Parameter(parts.patch.bias.clone().reshape(1, 3072, 1, 1))

        def forward(self, latent):                          # [21,48,30,52]
            y = self.conv(latent) * (1 / self.s) + self.bias   # [21,3072,15,26]
            return y.permute(0, 2, 3, 1).reshape(1, -1, 3072)

    return PatchEmbed().eval()


HEAD_PERM = [(j % 4) * 48 + j // 4 for j in range(192)]   # new feature (c, ph, pw) <- reference (ph, pw, c)


def build_head(parts, guard=True):
    torch, nn, F = _torch()

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            p = torch.tensor(HEAD_PERM)
            self.s = wscale_for(parts.proj_out.weight)
            self.w = nn.Parameter(parts.proj_out.weight[p] * self.s)
            self.b = nn.Parameter(parts.proj_out.bias[p].clone())

        def forward(self, hidden, head_mod):
            shift, scale = head_mod[:, 0:1], head_mod[:, 1:2]
            if guard:
                n = F.layer_norm(hidden * 0.0625, (3072,), eps=1e-6 / 256)
            else:
                n = F.layer_norm(hidden, (3072,), eps=1e-6)
            y = F.linear(n * (1 + scale) + shift, self.w) * (1 / self.s) + self.b   # [1,8190,192]
            y = y.reshape(21, 15, 26, 192).permute(0, 3, 1, 2).contiguous()   # (torch CPU pixel_shuffle needs it)
            return F.pixel_shuffle(y, 2)                    # [21,48,30,52]

    return Head().eval()


def load_parts():
    import wan22_parts as P
    return P.WanParts.from_file(str(STAGE / "small_parts.safetensors"))


def rel(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# ============================================================================ torch checks
def cmd_tae_torch_check(a):
    torch, nn, F = _torch()
    import wan22_taehv as TV
    res = {}
    lat = np.load(P2_FINAL["p0"])
    x = TV.latent_to_ntchw(lat)                              # [21,48,30,52]
    for variant in a.variants.split(","):
        m, dec = build_tae_chunk(variant, clamp=False)
        t0 = time.time()
        ref = torch.stack(list(dec.stream(x)))               # [84,3,480,832] pre-clamp
        ts = time.time() - t0
        mems = [torch.zeros(s) for s in MEM_SHAPES.values()]
        outs = []
        t0 = time.time()
        step = 3 if variant == "tae_chunk3" else 1
        for t in range(0, 21, step):
            r = m(x[t:t + step], *mems)
            outs.append(r[0])
            mems = list(r[1:])
        tc = time.time() - t0
        ours = torch.cat(outs, 0)
        d = (ours - ref).abs()
        res[variant] = dict(frames=list(ours.shape), max_abs_diff_preclamp=float(d.max()),
                            max_abs_diff_clamped=float((ours.clamp(0, 1) - ref.clamp(0, 1)).abs().max()),
                            ref_maxabs=float(ref.abs().max()), stream_s=round(ts, 2), chunked_s=round(tc, 2),
                            ok=bool(float(d.max()) <= 1e-4))
        print(variant, json.dumps(res[variant]), flush=True)
        del ref, ours, outs
    P3.mkdir(parents=True, exist_ok=True)
    (P3 / "tae_torch_check.json").write_text(json.dumps(dict(latent=str(P2_FINAL["p0"]), **res), indent=1))


def cmd_parts_torch_check(a):
    torch, nn, F = _torch()
    parts = load_parts()
    res = {}
    lat = torch.from_numpy(np.load(REF / "latent_noise_seed42.npy")).float()
    pe = build_patch(parts)
    ref = parts.patchify(lat)
    ours = pe(lat[0].permute(1, 0, 2, 3).contiguous())
    res["patch"] = dict(max_abs_diff=float((ours - ref).abs().max()), ref_maxabs=float(ref.abs().max()),
                        shape=list(ours.shape))
    hid = torch.from_numpy(np.load(REF / "hidden_ref_after_29.npy").astype(np.float32))[None]
    for t in TIMESTEPS:
        mod, shift, scale, _ = parts.time(float(t))
        ref = parts.head(hid, shift, scale, FHW)[0].permute(1, 0, 2, 3)
        hm = torch.cat([shift, scale], 1)
        for guard in (False, True):
            ours = build_head(parts, guard)(hid, hm)
            res[f"head_t{t}_guard{int(guard)}"] = dict(max_abs_diff=float((ours - ref).abs().max()),
                                                        ref_maxabs=float(ref.abs().max()), rel_l2=rel(ours, ref))
    for p in ("p0", "p1"):
        emb = torch.from_numpy(np.load(RES / "embeds" / f"{p}.npy").astype(np.float32)[:256])[None]
        ref = parts.text(emb)
        for eg in (True, False):
            ours = build_textproj(parts, exact_gelu=eg)(emb)
            res[f"textproj_{p}_{'native_gelu' if eg else 'exp_gelu'}"] = dict(
                max_abs_diff=float((ours - ref).abs().max()), rel_l2=rel(ours, ref), ref_maxabs=float(ref.abs().max()))
    vref = np.load(REF / "velocity_t1000.npy")[0].transpose(1, 0, 2, 3)
    mod, shift, scale, _ = parts.time(1000.0)
    ours = build_head(parts, True)(hid, torch.cat([shift, scale], 1)).numpy()
    res["head_t1000_vs_velocity_t1000_npy"] = dict(rel_l2=rel(ours, vref), max_abs_diff=float(np.abs(ours - vref).max()))
    for k, v in res.items():
        print(k, json.dumps(v), flush=True)
    P3.mkdir(parents=True, exist_ok=True)
    (P3 / "parts_torch_check.json").write_text(json.dumps(res, indent=1))


# ============================================================================ conversion
NAMES = {"tae": "TaeDecoder", "tae_unrolled": "TaeDecoderUnrolled", "tae_chunk3": "TaeDecoderChunk3",
         "textproj": "TextProj", "patch": "PatchEmbed", "head": "Head"}


def model_dir(model):
    return STAGE if model in ("tae", "textproj", "patch", "head") else P3 / "variants"


def cmd_convert(a):
    torch, nn, F = _torch()
    import coremltools as ct
    name = NAMES[a.model]
    d = model_dir(a.model)
    d.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    if a.model.startswith("tae"):
        m, _ = build_tae_chunk(a.model, clamp=True)
        ins, outs = tae_io(a.model)
        ex = tuple(torch.randn(s, generator=g) * 0.5 for _, s in ins)
    else:
        parts = load_parts()
        if a.model == "textproj":
            m = build_textproj(parts)
            ins, outs = [("text_emb", (1, 256, 4096))], ["text"]
        elif a.model == "patch":
            m = build_patch(parts)
            ins, outs = [("latent", (21, 48, 30, 52))], ["hidden"]
        else:
            m = build_head(parts, True)
            ins, outs = [("hidden", (1, 8190, 3072)), ("head_mod", (1, 2, 3072))], ["v"]
        del parts
        ex = tuple(torch.randn(s, generator=g) * 0.1 for _, s in ins)
    t0 = time.time()
    tr = torch.jit.trace(m, ex, strict=False)
    ml = ct.convert(tr, inputs=[ct.TensorType(name=k, shape=s, dtype=np.float16) for k, s in ins],
                    outputs=[ct.TensorType(name=k, dtype=np.float16) for k in outs],
                    minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16,
                    convert_to="mlprogram", skip_model_load=True)
    del tr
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
    info = dict(model=a.model, name=name, path=str(dst), inputs={k: list(s) for k, s in ins}, outputs=outs,
                convert_s=round(time.time() - t0, 1), n_params=sum(p.numel() for p in m.parameters()))
    (P3 / f"convert_{name}.json").write_text(json.dumps(info, indent=1))
    print("[convert]", json.dumps(info), flush=True)


# ============================================================================ constants
def cmd_constants(a):
    torch, nn, F = _torch()
    import run_wan22_lowmem as R
    parts = load_parts()
    sig = R.check_sigmas()
    out = {}
    for t in TIMESTEPS:
        mod, shift, scale, _ = parts.time(float(t))
        m = mod[0].numpy().astype(np.float32)
        h = torch.cat([shift, scale], 1)[0].numpy().astype(np.float32)
        assert m.shape == (6, 3072) and h.shape == (2, 3072)
        np.ascontiguousarray(m).tofile(STAGE / f"mod_t{t}.bin")
        np.ascontiguousarray(h).tofile(STAGE / f"head_t{t}.bin")
        out[t] = dict(mod_maxabs=float(np.abs(m).max()), head_maxabs=float(np.abs(h).max()))
    for nm in ("rope_cos", "rope_sin"):
        r = np.load(STAGE / f"{nm}.npy").astype(np.float32)
        assert r.shape == (8190, 128)
        np.ascontiguousarray(r).tofile(STAGE / f"{nm}.bin")
    sj = dict(timesteps=TIMESTEPS, sigmas=[sig[t] for t in TIMESTEPS], cfg=False,
              rule="v = model(x, t); x0 = x - sigma v; x <- (1 - sigma_next) x0 + sigma_next * noise; result = last x0",
              sigma_formula="shift 8 table: s = k/1000, sigma = 8 s / (1 + 7 s), nearest table timestep 1000 sigma")
    (STAGE / "sampler.json").write_text(json.dumps(sj, indent=1))
    print(json.dumps(dict(constants=out, sampler=sj)), flush=True)


# ============================================================================ Core ML checks (via runner)
def parse_runner(txt):
    """Same fields as convert_wan22_split.parse_runner (copied so no HTTP helper module is imported)."""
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
    r["devices"] = re.findall(r"^\s+(ANE|GPU|CPU|none)\s+ops=\s*(\d+)", txt, re.M)
    r["non_ane"] = re.findall(r"^\s+on (CPU|GPU|none): (.*)$", txt, re.M)
    e = re.findall(r"ERROR: (.*)", txt)
    if e:
        r["error"] = e[-1][:500]
    return r


def run_single(mc, inputs, out, log, predict=10, limit=1800):
    from wan_probe import watched
    cmd = [RUNNER, mc, "--predict", predict] + (["--inputs", inputs] if inputs else []) + (["--out", out] if out else [])
    st, wall, pk = watched(cmd, log, limit)
    txt = Path(log).read_text().rsplit("$ " + str(RUNNER), 1)[-1]
    r = parse_runner(txt)
    r.update(status=st, wall_s=round(wall, 1), watch=pk)
    return r


def wbin(path, arr):
    np.ascontiguousarray(np.asarray(arr, np.float32)).tofile(path)


def cmd_check_small(a):
    torch, nn, F = _torch()
    from wan_probe import du_mb
    parts = load_parts()
    work = P3 / "work" / a.model
    work.mkdir(parents=True, exist_ok=True)
    logs = P3 / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    name = NAMES[a.model]
    mc = STAGE / f"{name}.mlmodelc"
    cases = []
    if a.model == "textproj":
        tok = json.loads((RES / "embeds" / "tokens.json").read_text())
        for p in ("p0", "p1"):
            emb = np.load(RES / "embeds" / f"{p}.npy").astype(np.float32)
            L = tok[p]["tokens"]
            x = np.zeros((256, 4096), np.float32)
            x[:256] = emb[:256]
            assert np.all(emb[L:] == 0), "embedding not zero beyond L"
            ref = parts.text(torch.from_numpy(x)[None])[0].numpy()
            cases.append((p, {"text_emb": x}, ref, dict(L=L)))
    elif a.model == "patch":
        x1 = np.load(REF / "latent_noise_seed42.npy").astype(np.float32)
        # step-2 input of the phase-2 p0 run: (1 - s2) x0_step1 + s2 * noise(1042)
        s2 = 0.7567567567567568
        g = torch.Generator().manual_seed(1042)
        x0 = torch.from_numpy(np.load(P2_STEP["p0"](1))).float().reshape(LAT)
        x2 = ((1 - s2) * x0 + s2 * torch.randn(LAT, generator=g)).numpy()
        for nm, x in (("latent_noise_seed42", x1), ("p0_step2_input", x2)):
            ref = parts.patchify(torch.from_numpy(x))[0].numpy()
            cases.append((nm, {"latent": x[0].transpose(1, 0, 2, 3)}, ref, {}))
    else:
        hid = np.load(REF / "hidden_ref_after_29.npy").astype(np.float32)
        hm = np.fromfile(STAGE / "head_t1000.bin", np.float32).reshape(2, 3072)
        vref = np.load(REF / "velocity_t1000.npy")[0].transpose(1, 0, 2, 3)
        cases.append(("hidden_ref_after_29_t1000", {"hidden": hid, "head_mod": hm}, vref, {}))
    res = dict(model=name, path=str(mc), size_mb=du_mb(mc), cases={})
    for i, (nm, ins, ref, extra) in enumerate(cases):
        for k, v in ins.items():
            wbin(work / f"{k}.bin", v)
        r = run_single(mc, work, work / "out.bin", logs / f"check_{name}.log", predict=10 if i == 0 else 3)
        if r["status"] != "ok":
            res["cases"][nm] = r
            plog(f"check {name} {nm}: runner {r['status']}")
            continue
        ours = np.fromfile(work / "out.bin", np.float32)
        ours = ours.reshape(ref.shape)
        c = dict(rel_l2=rel(ours, ref), max_abs_diff=float(np.abs(ours - ref).max()), ref_maxabs=float(np.abs(ref).max()),
                 nonfinite=int((~np.isfinite(ours)).sum()), **extra)
        if a.model == "textproj":
            # caller-side compaction vs compact_text(parts.text(emb512), L)
            import wan22_parts as P
            L = extra["L"]
            emb = torch.from_numpy(np.load(RES / "embeds" / f"{nm}.npy").astype(np.float32))[None]
            t_ref, b_ref = P.compact_text(parts.text(emb), L)
            t_ours = ours.copy()
            t_ours[L + 1:] = 0
            b_ours = np.full(256, -1e4, np.float32)
            b_ours[:L] = 0
            b_ours[L] = math.log(512 - L)
            c["compact_text_max_abs_diff"] = float(np.abs(t_ours - t_ref[0].numpy()).max())
            c["compact_text_rel_l2"] = rel(t_ours, t_ref[0].numpy())
            c["text_bias_max_abs_diff"] = float(np.abs(b_ours - b_ref.numpy().ravel()).max())
            c["pad_row_rel_l2"] = rel(ours[L], t_ref[0, L].numpy())
        c["runner"] = {k: v for k, v in r.items() if k != "predict_runs_ms"}
        res["cases"][nm] = c
        plog(f"check {name} {nm}: {json.dumps({k: v for k, v in c.items() if k != 'runner'})}")
    for f in work.iterdir():
        f.unlink()
    work.rmdir()
    (P3 / f"check_{name}.json").write_text(json.dumps(res, indent=1))


def cmd_placement(a):
    """Runner single-model mode with random inputs (timing + placement only)."""
    from wan_probe import du_mb
    name = NAMES[a.model]
    mc = model_dir(a.model) / f"{name}.mlmodelc"
    logs = P3 / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    r = run_single(mc, None, None, logs / f"placement_{name}{a.suffix}.log", predict=a.predict)
    r.update(model=name, size_mb=du_mb(mc))
    (P3 / f"placement_{name}{a.suffix}.json").write_text(json.dumps(r, indent=1))
    plog(f"placement {name}{a.suffix}: {json.dumps(r)}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("tae-torch-check")
    c.add_argument("--variants", default="tae,tae_unrolled")
    sp.add_parser("parts-torch-check")
    c = sp.add_parser("convert")
    c.add_argument("--model", required=True, choices=list(NAMES))
    sp.add_parser("constants")
    c = sp.add_parser("check-small")
    c.add_argument("--model", required=True, choices=["textproj", "patch", "head"])
    c = sp.add_parser("placement")
    c.add_argument("--model", required=True, choices=list(NAMES))
    c.add_argument("--predict", type=int, default=10)
    c.add_argument("--suffix", default="")
    a = ap.parse_args()
    {"tae-torch-check": cmd_tae_torch_check, "parts-torch-check": cmd_parts_torch_check, "convert": cmd_convert,
     "constants": cmd_constants, "check-small": cmd_check_small, "placement": cmd_placement}[a.cmd](a)


if __name__ == "__main__":
    main()
