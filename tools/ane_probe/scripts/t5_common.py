"""Phase 4 (umT5-XXL text encoder on the ANE): shared paths and helpers.

convert_compile(): torch module -> iOS18 mlprogram FLOAT16 (fp16 I/O) [-> int8 linear weights] -> .mlmodelc
run_multi():       wan_probe_run --multi (one load, many input dirs, every output written as float32)
"""
import json, math, os, re, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MD = HERE.parent.parent.parent
STAGE = MD / "coreml_wan22_5b_480x832_81f"
RES = HERE.parent / "results" / "wan22_mac"
P4 = RES / "phase4"
TMP = P4 / "tmp"
LOGS = P4 / "logs"
RUNNER = HERE.parent / "results" / "wan_probe" / "wan_probe_run"
PY = sys.executable
TE = [f"text_encoder/model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)]
S = 256
D, H, DK, DFF = 4096, 64, 64, 10240
FP16_MAX = 65504.0
for _k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
    os.environ.pop(_k, None)


def plog(msg):
    P4.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    with open(P4 / "progress.log", "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def wbin(path, arr):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(np.asarray(arr, np.float32)).tofile(path)


def rbin(path, shape=None):
    x = np.fromfile(path, np.float32)
    return x if shape is None else x.reshape(shape)


def du_mb(path):
    o = subprocess.run(["du", "-sk", str(path)], capture_output=True, text=True).stdout.split()
    return round(int(o[0]) / 1024, 1) if o else None


def free_gb():
    o = subprocess.run(["df", "-g", "/System/Volumes/Data"], capture_output=True, text=True).stdout.split("\n")[1]
    return int(o.split()[3])


def convert_compile(module, ins, outs, name, out_dir, int8=False, int8_cfg=None, example_scale=0.1):
    """ins: [(name, shape)], outs: [names]. Returns (mlmodelc path, info). Removes the .mlpackage."""
    import torch
    import coremltools as ct
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    ex = tuple(torch.randn(s, generator=g) * example_scale for _, s in ins)
    t0 = time.time()
    with torch.no_grad():
        tr = torch.jit.trace(module, ex, strict=False)
    ml = ct.convert(tr, inputs=[ct.TensorType(name=k, shape=s, dtype=np.float16) for k, s in ins],
                    outputs=[ct.TensorType(name=k, dtype=np.float16) for k in outs],
                    minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16,
                    convert_to="mlprogram", skip_model_load=True)
    del tr
    t_conv = time.time() - t0
    if int8:
        import coremltools.optimize.coreml as cto
        cfg = int8_cfg or cto.OptimizationConfig(op_type_configs={
            "linear": cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel")})
        ml = cto.linear_quantize_weights(ml, config=cfg)
    quant = extract_quant(ml) if int8 else []
    t_q = time.time() - t0 - t_conv
    pkg = out_dir / f"{name}.mlpackage"
    if pkg.exists():
        shutil.rmtree(pkg)
    ml.save(str(pkg))
    del ml
    pkg_mb = du_mb(pkg)
    tmp = out_dir / f"_compile_{name}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    t1 = time.time()
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(tmp)], check=True, stdout=subprocess.DEVNULL)
    t_comp = time.time() - t1
    shutil.rmtree(pkg)
    dst = out_dir / f"{name}.mlmodelc"
    if dst.exists():
        shutil.rmtree(dst)
    (tmp / f"{name}.mlmodelc").rename(dst)
    tmp.rmdir()
    info = dict(name=name, path=str(dst), convert_s=round(t_conv, 1), quantize_s=round(t_q, 1),
                coremlcompiler_s=round(t_comp, 1), total_s=round(time.time() - t0, 1), mlpackage_mb=pkg_mb,
                mlmodelc_mb=du_mb(dst), int8=int8)
    if int8:
        info["_quant"] = quant
    return dst, info


def extract_quant(ml):
    """[(constexpr op name, consumer op type, int8 data, fp16 scale)] in program order."""
    out = []
    for f in ml._mil_program.functions.values():
        for op in f.operations:
            if op.op_type == "constexpr_blockwise_shift_scale":
                cons = [c.op_type for c in op.outputs[0].child_ops]
                out.append((op.name, cons, op.inputs["data"].val.copy(), op.inputs["scale"].val.copy()))
    return out


def parse_runner(txt):
    r = {}
    for key, pat in [("first_load_s", r"first load ([\d.]+)s"), ("second_load_s", r"second load ([\d.]+)s"),
                     ("predict_median_ms", r"predict median ([\d.]+) ms"), ("warmup_ms", r"warm-up prediction ([\d.]+) ms"),
                     ("ane_ops_pct", r"ANE\s+ops=\s*\d+ \(\s*([\d.]+)%\)"), ("ane_cost_pct", r"ANE\s+ops=.*est.cost=\s*([\d.]+)%"),
                     ("ops_total", r"ops total (\d+)"), ("final_peak_rss_mb", r"final peakRSS ([\d.]+) MB")]:
        m = re.findall(pat, txt)
        if m:
            r[key] = float(m[-1])
    r["devices"] = re.findall(r"^\s+(ANE|GPU|CPU|none)\s+ops=\s*(\d+)", txt, re.M)
    r["non_ane"] = re.findall(r"^\s+on (CPU|GPU|none): (.*)$", txt, re.M)
    r["case_predict_ms"] = [[float(v) for v in m.split(",")] for m in re.findall(r"case \d+ predict_ms ([\d.,]+)", txt)]
    e = re.findall(r"ERROR: (.*)", txt)
    if e:
        r["error"] = e[-1][:500]
    return r


def run_multi(mc, cases, log, units="ane", repeat=1, plan=True, limit=1800, watch=True):
    """cases: [(in_dir, out_dir)]. Returns parsed runner output (+status)."""
    cf = Path(log).with_suffix(".cases.txt")
    cf.parent.mkdir(parents=True, exist_ok=True)
    cf.write_text("".join(f"{a} {b}\n" for a, b in cases))
    cmd = [str(RUNNER), "--multi", str(mc), "--cases", str(cf), "--units", units, "--repeat", str(repeat)]
    if not plan:
        cmd.append("--no-plan")
    t0 = time.time()
    if watch:
        from wan_probe import watched
        st, wall, pk = watched(cmd, log, limit)
    else:
        with open(log, "a") as f:
            f.write(f"\n$ {' '.join(cmd)}\n")
            f.flush()
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=limit)
        st, wall, pk = ("ok" if p.returncode == 0 else f"exit {p.returncode}"), time.time() - t0, {}
    txt = Path(log).read_text().rsplit("$ " + str(RUNNER), 1)[-1]
    r = parse_runner(txt)
    r.update(status=st, wall_s=round(wall, 1), watch=pk, units=units)
    return r


def rel(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def f16(x):
    return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)


# ------------------------------------------------------------------ metrics of the brief (section 6)
def rms_normalise(x):
    x = np.asarray(x, np.float64)
    return x / np.sqrt((x * x).mean(-1, keepdims=True))


def layer_metrics(h_in, h_out, h_hat, R=None, massive_channels=None, n_massive=16):
    """h_in, h_out, h_hat: lists of [L_i, 4096] true-scale real rows (one per prompt). Returns the brief's metrics
    pooled over the group (norms over all rows of all prompts) plus per-prompt cos stats."""
    hi = np.concatenate([np.asarray(a, np.float64) for a in h_in])
    ho = np.concatenate([np.asarray(a, np.float64) for a in h_out])
    hh = np.concatenate([np.asarray(a, np.float64) for a in h_hat])
    if massive_channels is None:
        massive_channels = np.argsort(-np.abs(ho).max(0))[:n_massive]
    normal = np.setdiff1d(np.arange(ho.shape[1]), massive_channels)
    dlt = ho - hi
    err = hh - ho
    e_all = float(np.linalg.norm(err) / np.linalg.norm(dlt))
    e_norm = float(np.linalg.norm(err[:, normal]) / np.linalg.norm(dlt[:, normal]))
    a, b = rms_normalise(hh), rms_normalise(ho)
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    r = dict(e_upd_all=e_all, e_upd_normal=e_norm, cos_tok_min=float(cos.min()), cos_tok_mean=float(cos.mean()),
             finite=bool(np.isfinite(hh).all()), rows=int(hh.shape[0]),
             max_abs_hat=float(np.abs(hh).max()), massive_channels=[int(c) for c in massive_channels])
    if R is not None:
        r["max_abs_hat_over_R"] = float(np.abs(hh).max() / R)
        r["fp16_headroom"] = float(FP16_MAX / max(np.abs(hh).max() / R, 1e-30))
    return r
