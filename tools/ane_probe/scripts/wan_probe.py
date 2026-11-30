#!/usr/bin/env python3
"""Wan (2.1 T2V-1.3B / 2.2 TI2V-5B) single transformer block ANE probe.

Random weights, int8 linear weights (linear_symmetric, per output channel), fp16 compute, iOS18
mlprogram, static shapes. Query-chunked attention (no SDPA op), half-split 3D RoPE with cos/sin
tables as model inputs, RMSNorm written with x*x.

Model inputs : hidden [1,N,dim], text [1,512,dim], mod [1,6,dim], rope_cos [N,128], rope_sin [N,128]
Model output : hidden_out [1,N,dim]

WanBlockANE keeps the diffusers WanTransformerBlock parameter names (attn1.to_q.weight, ...,
ffn.net.0.proj.weight, ffn.net.2.weight, norm2.weight, scale_shift_table), so a diffusers state dict
loads with load_state_dict(strict=True); then call to_half_split() once to fold the RoPE head-dim
permutation into attn1.to_q / attn1.to_k rows+bias and attn1.norm_q / attn1.norm_k weights, and build
cos/sin with rope_tables_half(). (Self-attention RMSNorm is "across heads" over the whole dim, which is
invariant to a within-head permutation, so the fold is exact.)

Subcommands (python = sd35m-env/bin/python):
  check                                  fp32 exactness vs stock diffusers block, T,H,W=3,8,8, both sizes
  convert --size 5B --grid 13,15,26 --chunks 16 [--variant full|noattn|ffsplit] [--ref] --out DIR
                                         (child process) build, save inputs (+ torch fp32 ref), convert,
                                         int8, compile with coremlcompiler, delete .mlpackage
  chunkmodel --size 1.3B --n 32760 --qc 96 --out DIR
                                         (child process) standalone one-attention-chunk model (no weights)
  job NAME --size ... --grid ... --chunks ... [--variant ...] [--predict 5]
                                         orchestrator: disk check, convert under watchdog (40 min),
                                         time with wan_probe_run (25 min) under watchdog, error vs ref,
                                         append a JSON line to results/wan_probe/results.jsonl
  chunkjob NAME --size ... --n ... --qc ...   same for a chunk model
  summary                                write results/wan_probe/summary.md from results.jsonl
  caches                                 print cache / disk usage
  job/convert --split-max K              K>0: query split done in two levels of <=K pieces; K<0: no split op,
                                         each chunk sliced, concat in groups of <=|K| (a flat 512-way split
                                         crashes Core ML's Espresso TranslateSplit at load time)
  chunkjob/chunkmodel --layout hd|flat   inputs [1,H,S,D] or block-like [1,S,H*D] (both ran on CPU)
Drivers used for the probe: wan_probe_seq.sh (5B | 1.3B | 5Bextra | chunk), wan_probe_seq_sweep.sh,
wan_probe_seq_n32760.sh (set PY to a Python with torch, diffusers and coremltools).

Watchdog: the child is killed when system available memory < 4 GB, child-tree RSS > 12 GB or wall
time exceeds the limit. One heavy process at a time. Timing helper: wan_probe_run.swift, compiled
with `swiftc -O -parse-as-library wan_probe_run.swift -o results/wan_probe/wan_probe_run`.
"""
import argparse, json, math, os, re, statistics, subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "results" / "wan_probe"
PY = sys.executable
RUNNER = OUT / "wan_probe_run"
TXT, HD = 512, 128

SIZES = {
    "5B": dict(dim=3072, ffn_dim=14336, heads=24),
    "1.3B": dict(dim=1536, ffn_dim=8960, heads=12),
}

# ----------------------------------------------------------------------------- model (torch)
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402


class RMSNormANE(nn.Module):
    """diffusers RMSNorm (weight, no bias) with x*x instead of pow(2)."""

    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + self.eps) * self.weight


SPLIT_MAX = 0   # >0: never emit a split/concat with more than this many pieces (two-level split)
# (Core ML's Espresso MIL translator crashed with SIGBUS in TranslateSplit on a 512-way split.)


def chunked_attention(q, k, v, n_chunks):
    """q [1,H,Sq,D], k/v [1,H,Sk,D] -> [1,H,Sq,D]; n_chunks query chunks, exact softmax."""
    kt = k.transpose(-1, -2)
    q = q * q.shape[-1] ** -0.5
    if n_chunks <= 1:
        return torch.matmul(torch.softmax(torch.matmul(q, kt), dim=-1), v)
    size = math.ceil(q.shape[2] / n_chunks)
    one = lambda qc: torch.matmul(torch.softmax(torch.matmul(qc, kt), dim=-1), v)  # noqa: E731
    if SPLIT_MAX < 0:   # no split op at all: slice each chunk, concat in groups of <= -SPLIT_MAX
        sq = q.shape[2]
        outs = [one(q[:, :, i:min(i + size, sq)]) for i in range(0, sq, size)]
        g = -SPLIT_MAX
        return torch.cat([torch.cat(outs[i:i + g], dim=2) for i in range(0, len(outs), g)], dim=2)
    if SPLIT_MAX and n_chunks > SPLIT_MAX:
        per = math.ceil(n_chunks / math.ceil(n_chunks / SPLIT_MAX))   # chunks per group
        return torch.cat([torch.cat([one(qc) for qc in g.split(size, dim=2)], dim=2)
                          for g in q.split(size * per, dim=2)], dim=2)
    return torch.cat([one(qc) for qc in q.split(size, dim=2)], dim=2)


class WanAttnANE(nn.Module):
    """Mirrors diffusers Attention as used by WanTransformerBlock (bias=True, qk_norm rms_norm_across_heads)."""

    def __init__(self, dim, heads, eps):
        super().__init__()
        self.heads = heads
        self.to_q, self.to_k, self.to_v = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.norm_q, self.norm_k = RMSNormANE(dim, eps), RMSNormANE(dim, eps)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim), nn.Identity()])

    def heads_first(self, x):  # [1,S,dim] -> [1,H,S,D]
        return x.unflatten(2, (self.heads, -1)).transpose(1, 2)

    def forward(self, x, ctx=None, cos=None, sin=None, n_chunks=1, noattn=False):
        ctx = x if ctx is None else ctx
        q = self.heads_first(self.norm_q(self.to_q(x)))
        k = self.heads_first(self.norm_k(self.to_k(ctx)))
        v = self.heads_first(self.to_v(ctx))
        if cos is not None:
            q, k = rot_half(q, cos, sin), rot_half(k, cos, sin)
        if noattn:   # self-attention removed: v passed through (q/k kept alive so the projections stay)
            o = v + 0.0 * (q + k)
        else:
            o = chunked_attention(q, k, v, n_chunks)
        return self.to_out[0](o.transpose(1, 2).flatten(2, 3))


def rot_half(x, cos, sin):
    """x [1,H,S,D] in half-split layout [real | imag]; cos/sin [S,D] (each half repeated)."""
    h = x.shape[-1] // 2
    return x * cos + torch.cat([-x[..., h:], x[..., :h]], dim=-1) * sin


class GeluProj(nn.Module):
    def __init__(self, dim, inner):
        super().__init__()
        self.proj = nn.Linear(dim, inner)

    def forward(self, x):
        return F.gelu(self.proj(x), approximate="tanh")


class FFN(nn.Module):
    """diffusers FeedForward(activation_fn='gelu-approximate'): net = [GELU(proj), Dropout, Linear]."""

    def __init__(self, dim, inner):
        super().__init__()
        self.net = nn.ModuleList([GeluProj(dim, inner), nn.Identity(), nn.Linear(inner, dim)])
        self.piece = 0   # >0: write as pieces of this width (same maths)

    def forward(self, x):
        if not self.piece:
            return self.net[2](self.net[0](x))
        w1, b1 = self.net[0].proj.weight, self.net[0].proj.bias
        w2, b2 = self.net[2].weight, self.net[2].bias
        y = None
        for i in range(0, w1.shape[0], self.piece):
            s = slice(i, i + self.piece)
            t = F.linear(F.gelu(F.linear(x, w1[s], b1[s]), approximate="tanh"), w2[:, s], b2 if i == 0 else None)
            y = t if y is None else y + t
        return y


class WanBlockANE(nn.Module):
    def __init__(self, dim, ffn_dim, heads, eps=1e-6, cross_attn_norm=True, q_chunks=16, x_chunks=1,
                 variant="full"):
        super().__init__()
        self.dim, self.eps, self.q_chunks, self.x_chunks, self.variant = dim, eps, q_chunks, x_chunks, variant
        self.attn1 = WanAttnANE(dim, heads, eps)
        self.attn2 = WanAttnANE(dim, heads, eps)
        self.norm2 = nn.LayerNorm(dim, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.ffn = FFN(dim, ffn_dim)
        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, dim) / dim ** 0.5)
        if variant == "ffsplit":
            self.ffn.piece = ffn_piece(ffn_dim)

    def forward(self, hidden, text, mod, rope_cos, rope_sin):
        e = self.scale_shift_table + mod
        shift, scale, gate, c_shift, c_scale, c_gate = (e[:, i:i + 1] for i in range(6))
        n = F.layer_norm(hidden, (self.dim,), eps=self.eps) * (1 + scale) + shift
        a = self.attn1(n, cos=rope_cos, sin=rope_sin, n_chunks=self.q_chunks, noattn=self.variant == "noattn")
        hidden = hidden + a * gate
        hidden = hidden + self.attn2(self.norm2(hidden), ctx=text, n_chunks=self.x_chunks)
        n = F.layer_norm(hidden, (self.dim,), eps=self.eps) * (1 + c_scale) + c_shift
        return hidden + self.ffn(n) * c_gate

    @torch.no_grad()
    def to_half_split(self):
        """Fold the interleaved->half-split head-dim permutation into attn1 q/k (call once after loading)."""
        a = self.attn1
        p = torch.cat([torch.arange(0, HD, 2), torch.arange(1, HD, 2)])
        full = torch.cat([h * HD + p for h in range(a.heads)])
        for lin in (a.to_q, a.to_k):
            lin.weight.copy_(lin.weight[full].clone())
            lin.bias.copy_(lin.bias[full].clone())
        for m in (a.norm_q, a.norm_k):
            m.weight.copy_(m.weight[full].clone())
        return self


def ffn_piece(ffn_dim, limit=3072):
    return max(w for w in range(128, limit + 1, 128) if ffn_dim % w == 0)


def stock_rope(T, H, W):
    """diffusers WanRotaryPosEmbed output (complex [1,1,N,64]) for a latent T x 2H x 2W, patch (1,2,2)."""
    from diffusers.models.transformers.transformer_wan import WanRotaryPosEmbed
    rope = WanRotaryPosEmbed(HD, (1, 2, 2), 1024)
    return rope(torch.zeros(1, 1, T, 2 * H, 2 * W))


def rope_tables_half(freqs):
    f = freqs[0, 0]
    c, s = f.real.float(), f.imag.float()
    return torch.cat([c, c], -1).contiguous(), torch.cat([s, s], -1).contiguous()


def make_inputs(size, T, H, W, seed=0):
    d = SIZES[size]["dim"]
    g = torch.Generator().manual_seed(seed + 1)
    n = T * H * W
    hidden = torch.randn(1, n, d, generator=g)
    text = torch.randn(1, TXT, d, generator=g) * 0.1
    mod = torch.randn(1, 6, d, generator=g) * 0.1   # stands in for time_proj(temb).unflatten(1,(6,-1))
    cos, sin = rope_tables_half(stock_rope(T, H, W))
    return dict(hidden=hidden, text=text, mod=mod, rope_cos=cos, rope_sin=sin)


def build(size, q_chunks, x_chunks=1, variant="full", seed=0):
    torch.manual_seed(seed)
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock
    c = SIZES[size]
    stock = WanTransformerBlock(c["dim"], c["ffn_dim"], c["heads"], qk_norm="rms_norm_across_heads",
                                cross_attn_norm=True, eps=1e-6).eval()
    # randomise everything (diffusers inits norms to 1/0, biases to small uniform)
    with torch.no_grad():
        for name, p in stock.named_parameters():
            if "norm" in name:
                p.copy_(1 + 0.1 * torch.randn_like(p) if name.endswith("weight") else 0.1 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.02 * torch.randn_like(p))
    new = WanBlockANE(c["dim"], c["ffn_dim"], c["heads"], q_chunks=q_chunks, x_chunks=x_chunks, variant=variant)
    new.load_state_dict(stock.state_dict(), strict=True)
    new.to_half_split().eval()
    return stock, new


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm()).item()


def cmd_check(a):
    T, H, W = 3, 8, 8
    res = {}
    for size in ("5B", "1.3B"):
        stock, new = build(size, q_chunks=5, x_chunks=2)
        x = make_inputs(size, T, H, W)
        freqs = stock_rope(T, H, W)
        with torch.no_grad():
            r = stock(x["hidden"], x["text"], x["mod"], freqs)
            y = new(**x)
            new.q_chunks, new.x_chunks = 1, 1
            y1 = new(**x)
            new.ffn.piece = ffn_piece(SIZES[size]["ffn_dim"])
            y2 = new(**x)
        res[size] = dict(chunked=rel(y, r), unchunked=rel(y1, r), ffsplit=rel(y2, r))
        print(f"[check] {size} grid {T}x{H}x{W} N={T*H*W}: rel L2 vs stock diffusers fp32: "
              f"q-chunked(5)/x-chunked(2) {res[size]['chunked']:.3e}, unchunked {res[size]['unchunked']:.3e}, "
              f"ffn split ({new.ffn.piece}) {res[size]['ffsplit']:.3e}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check.json").write_text(json.dumps(res, indent=1))


def fake_int8(model):
    """Emulate coremltools linear_symmetric int8 per-output-channel on every nn.Linear weight."""
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.Linear):
                w = m.weight
                s = w.abs().amax(1, keepdim=True) / 127
                w.copy_((w / s).round().clamp(-127, 127) * s)


def x_chunks_for(size, n):
    h = SIZES[size]["heads"]
    return max(1, math.ceil(h * n * TXT * 2 / 100e6))


def cmd_convert(a):
    import coremltools as ct
    import coremltools.optimize.coreml as cto
    T, H, W = map(int, a.grid.split(","))
    n = T * H * W
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    xc = x_chunks_for(a.size, n)
    global SPLIT_MAX
    SPLIT_MAX = a.split_max
    _, mod = build(a.size, a.chunks, xc, a.variant)
    del _
    x = make_inputs(a.size, T, H, W)
    names = ["hidden", "text", "mod", "rope_cos", "rope_sin"]
    ind = d / "inputs"
    ind.mkdir(exist_ok=True)
    for k in names:
        x[k].numpy().astype(np.float32).tofile(ind / f"{k}.bin")
    meta = dict(size=a.size, grid=[T, H, W], n=n, q_chunks=a.chunks, x_chunks=xc, variant=a.variant,
                q_chunk_len=math.ceil(n / a.chunks),
                score_mb=SIZES[a.size]["heads"] * math.ceil(n / a.chunks) * n * 2 / 1e6,
                ffn_piece=mod.ffn.piece)
    if a.ref:
        t0 = time.time()
        with torch.no_grad():
            r = mod(**x)
        r.numpy().astype(np.float32).tofile(d / "ref_fp32.bin")
        import copy
        mq = copy.deepcopy(mod)
        fake_int8(mq)
        with torch.no_grad():
            rq = mq(**x)
        rq.numpy().astype(np.float32).tofile(d / "ref_fp32_int8w.bin")
        meta["ref_s"] = time.time() - t0
        meta["rel_int8w_vs_fp32_torch"] = rel(rq, r)
        del mq, r, rq
        print(f"[convert] torch refs {meta['ref_s']:.0f}s, int8-weight emulation vs fp32 rel {meta['rel_int8w_vs_fp32_torch']:.3e}", flush=True)
    ex = tuple(x[k] for k in names)
    t0 = time.time()
    with torch.no_grad():
        tr = torch.jit.trace(mod, ex, strict=False)
    del mod
    ml = ct.convert(tr, inputs=[ct.TensorType(name=k, shape=t.shape) for k, t in zip(names, ex)],
                    outputs=[ct.TensorType(name="hidden_out")], minimum_deployment_target=ct.target.iOS18,
                    compute_precision=ct.precision.FLOAT16, convert_to="mlprogram", skip_model_load=True)
    t_conv = time.time() - t0
    ml = cto.linear_quantize_weights(ml, config=cto.OptimizationConfig(
        op_type_configs={"linear": cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8")}))
    pkg = d / "model.mlpackage"
    ml.save(str(pkg))
    del ml, tr
    t_q = time.time() - t0
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(d)], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["rm", "-rf", str(pkg)])
    meta.update(trace_convert_s=t_conv, convert_quant_save_s=t_q, convert_total_s=time.time() - t0)
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[convert] done {json.dumps(meta)}", flush=True)


class ChunkAttn(nn.Module):
    def forward(self, q, k, v):
        return chunked_attention(q, k, v, 1)


class ChunkAttnFlat(nn.Module):
    """Same maths, block-like layout: q [1,qc,H*D], k/v [1,N,H*D] -> [1,qc,H*D] (heads split inside).
    (The [1,H,S,D]-input version was placed entirely on the CPU by Core ML.)"""

    def __init__(self, heads):
        super().__init__()
        self.h = heads

    def forward(self, q, k, v):
        f = lambda x: x.unflatten(2, (self.h, -1)).transpose(1, 2)  # noqa: E731
        return chunked_attention(f(q), f(k), f(v), 1).transpose(1, 2).flatten(2, 3)


def cmd_chunkmodel(a):
    import coremltools as ct
    h = SIZES[a.size]["heads"]
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    if a.layout == "flat":
        ex = (torch.randn(1, a.qc, h * HD, generator=g), torch.randn(1, a.n, h * HD, generator=g),
              torch.randn(1, a.n, h * HD, generator=g))
        net = ChunkAttnFlat(h)
    else:
        ex = (torch.randn(1, h, a.qc, HD, generator=g), torch.randn(1, h, a.n, HD, generator=g),
              torch.randn(1, h, a.n, HD, generator=g))
        net = ChunkAttn()
    ind = d / "inputs"
    ind.mkdir(exist_ok=True)
    for k, t in zip("qkv", ex):
        t.numpy().astype(np.float32).tofile(ind / f"{k}.bin")
    with torch.no_grad():
        net(*ex).numpy().astype(np.float32).tofile(d / "ref_fp32.bin")
    t0 = time.time()
    tr = torch.jit.trace(net.eval(), ex)
    ml = ct.convert(tr, inputs=[ct.TensorType(name=k, shape=t.shape) for k, t in zip("qkv", ex)],
                    outputs=[ct.TensorType(name="o")], minimum_deployment_target=ct.target.iOS18,
                    compute_precision=ct.precision.FLOAT16, convert_to="mlprogram", skip_model_load=True)
    pkg = d / "model.mlpackage"
    ml.save(str(pkg))
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(d)], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["rm", "-rf", str(pkg)])
    meta = dict(size=a.size, n=a.n, qc=a.qc, heads=h, chunk_model=True, layout=a.layout,
                score_mb=h * a.qc * a.n * 2 / 1e6, convert_total_s=time.time() - t0)
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[chunk] done {json.dumps(meta)}", flush=True)


# ----------------------------------------------------------------------------- watchdog / orchestration
def avail_gb():
    """psutil's macOS formula (free + inactive [+ speculative]) computed from the native vm_stat.
    psutil 7.0 inside this x86_64 (Rosetta) Python multiplies page counts by 4 KB instead of the real
    16 KB page size and reports 4x too little, so it is not used directly."""
    o = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", o).group(1))
    g = lambda k: int(re.search(k + r":\s+(\d+)", o).group(1))  # noqa: E731
    return (g("Pages free") + g("Pages inactive") + g("Pages speculative")) * page / 2 ** 30


def tree_rss_gb(p):
    """RSS of the child and all its descendants, from the native ps (KB)."""
    o = subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True).stdout
    kids, rss = {}, {}
    for l in o.splitlines():
        a, b, c = map(int, l.split())
        kids.setdefault(b, []).append(a)
        rss[a] = c
    tot, todo = 0, [p.pid]
    while todo:
        x = todo.pop()
        tot += rss.get(x, 0)
        todo += kids.get(x, [])
    return tot / 2 ** 20


def watched(cmd, log, limit_s, min_avail=4.0, max_rss=12.0):
    """Run cmd as its own process (own process group), append output to log; returns (status, wall_s, peaks)."""
    import psutil
    t0 = time.time()
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(map(str, cmd))}\n")
        f.flush()
        proc = subprocess.Popen(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        p = psutil.Process(proc.pid)
        status, peak_rss, min_av = "ok", 0.0, 99.0
        while proc.poll() is None:
            av, rss = avail_gb(), tree_rss_gb(p)
            peak_rss, min_av = max(peak_rss, rss), min(min_av, av)
            el = time.time() - t0
            kill = ("killed: memory (avail %.1f GB)" % av if av < min_avail else
                    "killed: memory (child RSS %.1f GB)" % rss if rss > max_rss else
                    "killed: timeout (%.0f s)" % el if el > limit_s else None)
            if kill:
                status = kill
                try:
                    os.killpg(proc.pid, 9)
                except OSError:
                    pass
                proc.wait()
                break
            time.sleep(0.5)
        if status == "ok" and proc.returncode != 0:
            status = f"failed: exit {proc.returncode}"
        f.write(f"[watchdog] {status} wall {time.time() - t0:.1f}s peak child-tree RSS {peak_rss:.2f} GB "
                f"min system avail {min_av:.1f} GB\n")
    return status, time.time() - t0, dict(peak_tree_rss_gb=round(peak_rss, 2), min_avail_gb=round(min_av, 1))


def free_gb():
    o = subprocess.run(["df", "-g", "/System/Volumes/Data"], capture_output=True, text=True).stdout.split("\n")[1]
    return int(o.split()[3])


def du_mb(path):
    o = subprocess.run(["du", "-sk", str(path)], capture_output=True, text=True).stdout.split()
    return round(int(o[0]) / 1024) if o else None


def caches():
    home = Path.home()
    uc = subprocess.run(["getconf", "DARWIN_USER_CACHE_DIR"], capture_output=True, text=True).stdout.strip()
    return {"~/Library/Caches": du_mb(home / "Library/Caches"),
            "~/Library/Caches/com.apple.e5rt.e5bundlecache": du_mb(home / "Library/Caches/com.apple.e5rt.e5bundlecache"),
            "DARWIN_USER_CACHE_DIR": du_mb(uc),
            "/Library/Caches/com.apple.aned (readable part)": du_mb("/Library/Caches/com.apple.aned"),
            "disk_free_gb": free_gb()}


def ane_compiler_ps():
    o = subprocess.run(["ps", "-axo", "pid,pcpu,rss,etime,comm"], capture_output=True, text=True).stdout
    return [l.strip() for l in o.splitlines() if "ANECompiler" in l or "aned" in l.split("/")[-1]]


def read_bin(p, shape=None):
    x = np.fromfile(p, dtype=np.float32)
    return x if shape is None else x.reshape(shape)


def run_and_measure(name, d, log, predict, res):
    if not RUNNER.exists():
        subprocess.run(["swiftc", "-O", "-parse-as-library", str(ROOT / "wan_probe_run.swift"), "-o", str(RUNNER)], check=True)
    mc = d / "model.mlmodelc"
    res["mlmodelc_mb"] = du_mb(mc)
    out_bin = d / "out_ane.bin"
    st, wall, pk = watched([RUNNER, mc, "--predict", predict, "--inputs", d / "inputs", "--out", out_bin],
                           log, 25 * 60)
    res.update(run_status=st, run_wall_s=round(wall, 1), run_watch=pk)
    if st.startswith("killed: timeout"):
        time.sleep(2)
        res["ane_compiler_after_kill"] = ane_compiler_ps()
    # parse runner output (last run section of the log)
    txt = Path(log).read_text().rsplit("$ " + str(RUNNER), 1)[-1]
    for key, pat in [("first_load_s", r"first load ([\d.]+)s"), ("second_load_s", r"second load ([\d.]+)s"),
                     ("predict_median_ms", r"predict median ([\d.]+) ms"), ("peak_rss_mb", r"peakRSS ([\d.]+) MB\s*$"),
                     ("ane_ops_pct", r"ANE\s+ops=\s*\d+ \(\s*([\d.]+)%\)"), ("ane_cost_pct", r"ANE\s+ops=.*est.cost=\s*([\d.]+)%")]:
        m = re.findall(pat, txt, re.M)
        if m:
            res[key] = float(m[-1])
    m = re.search(r"predict runs ms: (.*)", txt)
    if m:
        res["predict_runs_ms"] = m.group(1).strip()
    nonane = re.findall(r"^\s+on (CPU|GPU|none): (.*)$", txt, re.M)
    res["non_ane_ops"] = "; ".join(f"{a}: {b}" for a, b in nonane) if nonane else ("-" if "ANE " in txt else "?")
    m = re.findall(r"ops total (\d+)", txt)
    if m:
        res["ops_total"] = int(m[-1])
    err = re.findall(r"ERROR: (.*)", txt)
    if err:
        res["run_error"] = err[-1][:500]
    if out_bin.exists():
        y = read_bin(out_bin)
        res["out_nonfinite"] = int((~np.isfinite(y)).sum())
        for refn, key in (("ref_fp32.bin", "rel_ane_vs_fp32"), ("ref_fp32_int8w.bin", "rel_ane_vs_fp32_int8w")):
            if (d / refn).exists():
                r = read_bin(d / refn)
                ok = np.isfinite(y)
                res[key] = float(np.linalg.norm((y[ok] - r[ok]).astype(np.float64)) / np.linalg.norm(r.astype(np.float64)))
        out_bin.unlink()


def append(res):
    with open(OUT / "results.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    print("[job] " + json.dumps(res), flush=True)


def cmd_job(a):
    d = OUT / a.name
    d.mkdir(parents=True, exist_ok=True)
    log = d / "log.txt"
    T, H, W = map(int, a.grid.split(","))
    res = dict(name=a.name, size=a.size, grid=f"{T}x{H}x{W}", n=T * H * W, q_chunks=a.chunks, variant=a.variant,
               caches_before=caches(), t_start=time.strftime("%H:%M:%S"))
    if res["caches_before"]["disk_free_gb"] < 15:
        res["convert_status"] = "skipped: disk < 15 GB"
        return append(res)
    cmd = [PY, ROOT / "wan_probe.py", "convert", "--size", a.size, "--grid", a.grid, "--chunks", a.chunks,
           "--variant", a.variant, "--split-max", a.split_max, "--out", d] + (["--ref"] if T * H * W <= 8190 and a.ref else [])
    st, wall, pk = watched(cmd, log, 40 * 60)
    res.update(convert_status=st, convert_wall_s=round(wall, 1), convert_watch=pk)
    if (d / "meta.json").exists():
        res["meta"] = json.loads((d / "meta.json").read_text())
    if st == "ok":
        run_and_measure(a.name, d, log, a.predict, res)
    res["caches_after"] = caches()
    append(res)


def cmd_chunkjob(a):
    d = OUT / a.name
    d.mkdir(parents=True, exist_ok=True)
    log = d / "log.txt"
    res = dict(name=a.name, size=a.size, n=a.n, chunk_model=True, qc=a.qc, layout=a.layout, caches_before=caches(),
               t_start=time.strftime("%H:%M:%S"))
    if res["caches_before"]["disk_free_gb"] < 15:
        res["convert_status"] = "skipped: disk < 15 GB"
        return append(res)
    st, wall, pk = watched([PY, ROOT / "wan_probe.py", "chunkmodel", "--size", a.size, "--n", a.n, "--qc", a.qc, "--layout", a.layout,
                            "--out", d], log, 40 * 60)
    res.update(convert_status=st, convert_wall_s=round(wall, 1), convert_watch=pk)
    if (d / "meta.json").exists():
        res["meta"] = json.loads((d / "meta.json").read_text())
    if st == "ok":
        run_and_measure(a.name, d, log, a.predict, res)
    res["caches_after"] = caches()
    append(res)


def cmd_summary(a):
    rows = [json.loads(l) for l in (OUT / "results.jsonl").read_text().splitlines() if l.strip()]
    hdr = ["model", "size", "grid / N", "q chunks (len, score MB)", "variant", "convert", "convert s",
           "mlmodelc MB", "ANE ops % (cost %)", "non-ANE ops", "first load s", "2nd load s", "warm median ms (runs)",
           "peak RSS MB", "rel err vs fp32 (vs int8w)", "nonfinite", "run status"]
    L = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rows:
        m = r.get("meta", {})
        f = lambda k, fmt="{}": (fmt.format(r[k]) if r.get(k) is not None else "")  # noqa: E731
        if r.get("chunk_model"):
            gridn, ch, var = f"N={r['n']}", f"1 chunk, qc={r['qc']} ({m.get('score_mb', 0):.0f} MB)", "attn chunk only"
        else:
            gridn = f"{r['grid']} / {r['n']}"
            qlen = math.ceil(r["n"] / r["q_chunks"])
            smb = SIZES[r["size"]]["heads"] * qlen * r["n"] * 2 / 1e6
            ch = f"{r['q_chunks']} ({qlen}, {smb:.0f} MB); x {x_chunks_for(r['size'], r['n'])}"
            var = r["variant"] + (f" (piece {m.get('ffn_piece')})" if r["variant"] == "ffsplit" else "")
        err = ""
        if r.get("rel_ane_vs_fp32") is not None:
            err = f"{r['rel_ane_vs_fp32']:.2e}" + (f" ({r['rel_ane_vs_fp32_int8w']:.2e})" if r.get("rel_ane_vs_fp32_int8w") is not None else "")
        L.append("| " + " | ".join([
            r["name"], r["size"], gridn, ch, var, r.get("convert_status", ""), f("convert_wall_s", "{:.0f}"),
            f("mlmodelc_mb"), (f"{r['ane_ops_pct']:.1f} ({r.get('ane_cost_pct', 0):.1f})" if r.get("ane_ops_pct") is not None else ""),
            r.get("non_ane_ops", ""), f("first_load_s", "{:.1f}"), f("second_load_s", "{:.1f}"),
            (f"{r['predict_median_ms']:.1f} ({r.get('predict_runs_ms', '')})" if r.get("predict_median_ms") is not None else ""),
            f("peak_rss_mb", "{:.0f}"), err, f("out_nonfinite"),
            r.get("run_status", "") + (" " + r["run_error"] if r.get("run_error") else "")]) + " |")
    extra = (OUT / "summary_notes.md").read_text() if (OUT / "summary_notes.md").exists() else ""
    chk = (OUT / "check.json").read_text() if (OUT / "check.json").exists() else ""
    (OUT / "summary.md").write_text("# Wan single-block ANE probe (random weights, int8 linear weights, fp16)\n\n"
                                    "Generated by scripts/wan_probe.py summary from results.jsonl; raw logs in <model>/log.txt.\n\n"
                                    "## fp32 exactness vs stock diffusers WanTransformerBlock (T,H,W = 3,8,8)\n\n```\n" + chk +
                                    "\n```\n\n## Results\n\n" + "\n".join(L) + "\n\n" + extra)
    print((OUT / "summary.md").read_text())


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("check")
    c = sp.add_parser("convert")
    c.add_argument("--size", choices=SIZES, required=True)
    c.add_argument("--grid", required=True)
    c.add_argument("--chunks", type=int, required=True)
    c.add_argument("--variant", default="full", choices=["full", "noattn", "ffsplit"])
    c.add_argument("--ref", action="store_true")
    c.add_argument("--split-max", type=int, default=0)
    c.add_argument("--out", required=True)
    c = sp.add_parser("chunkmodel")
    c.add_argument("--size", choices=SIZES, required=True)
    c.add_argument("--n", type=int, required=True)
    c.add_argument("--qc", type=int, required=True)
    c.add_argument("--layout", default="hd", choices=["hd", "flat"])
    c.add_argument("--out", required=True)
    for nm in ("job", "chunkjob"):
        c = sp.add_parser(nm)
        c.add_argument("name")
        c.add_argument("--size", choices=SIZES, required=True)
        c.add_argument("--predict", type=int, default=5)
        if nm == "job":
            c.add_argument("--grid", required=True)
            c.add_argument("--chunks", type=int, required=True)
            c.add_argument("--variant", default="full", choices=["full", "noattn", "ffsplit"])
            c.add_argument("--no-ref", dest="ref", action="store_false")
            c.add_argument("--split-max", type=int, default=0)
        else:
            c.add_argument("--n", type=int, required=True)
            c.add_argument("--qc", type=int, required=True)
            c.add_argument("--layout", default="hd", choices=["hd", "flat"])
    sp.add_parser("summary")
    sp.add_parser("caches")
    a = ap.parse_args()
    if a.cmd == "caches":
        print(json.dumps(caches(), indent=1), "\n".join(ane_compiler_ps()))
        return
    {"check": cmd_check, "convert": cmd_convert, "chunkmodel": cmd_chunkmodel, "job": cmd_job,
     "chunkjob": cmd_chunkjob, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
