#!/usr/bin/env python3
"""taew2_2 tiny video DECODER for Wan 2.2 latents (48 ch, 16x spatial, 4x temporal), own torch implementation.

Architecture after madebyollin/taehv taehv.py (MIT; TAEHV decoder, non-"super" variant), with module names matching
the diffusers AutoencoderTinyVideo checkpoint YiYiXu/taew2_2-diffusers (diffusion_pytorch_model.safetensors), so
the decoder keys load strictly. Decoder (original nn.Sequential index in brackets):
  [0] Clamp tanh(x/3)*3   [1] conv_in 3x3 48->256   [2] ReLU
  per block b (n_f = 256, 128, 64 -> out 128, 64, 64):
     3 x MemBlock(n): relu(conv3(relu(conv2(relu(conv1(cat[x, past]))))) + x)   (past = previous frame's INPUT)
     Upsample nearest x2;  TGrow: 1x1 conv n -> n*stride (no bias), split into `stride` frames (stride 1, 2, 2)
     conv_out 3x3 n -> next (no bias)
  [22] ReLU  [23] conv_out 3x3 64 -> 12;  pixel_shuffle(2) -> RGB;  first 3 frames trimmed (4T - 3 frames).
Latent input: the denoiser's normalised latents [1,48,T,H,W] (no mean/std step), permuted to N,T,C,H,W here.

Value range: taehv.py returns clamp(x, 0, 1); the diffusers card says frames in [-1, 1]. The diffusers class source
could not be located (see `check` output); `check` measures the pre-clamp output distribution to decide.

Usage (python = sd35m-env/bin/python; run under wan22_watch.py):
  wan22_taehv.py check  --latent X.npy [--frames 3] --out JSON    strict-load report, sequential vs batched decode
                                                                   on the first latent frames, pre-clamp range
  wan22_taehv.py decode --latent X.npy --prefix OUT/p0 [--fps 24] [--pm1]
        sequential (frame-by-frame, bounded memory) decode -> OUT/p0.mp4 (cv2 mp4v, else AVFoundation avc1), OUT/p0_sheet.png (12 frames
        4x3, 1664 px wide), OUT/p0_frame_{first,mid,last}.png, OUT/p0_decode.json (time, ranges)
  wan22_taehv.py compare --a REF.npy --b OURS.npy --labels PyTorch,CoreML --out SHEET.png
        decode both, sheet of the same 4 frames: row 1 a, row 2 b, row 3 |a-b| x4
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE.parent.parent.parent / "coreml_wan22_5b_480x832_81f" / "taew2_2" / "diffusion_pytorch_model.safetensors"
N_F = [256, 128, 64, 64]
TIME_UP = (False, True, True)
LATENT_C, PATCH = 48, 2
torch.set_grad_enabled(False)


def conv3(i, o, bias=True):
    return nn.Conv2d(i, o, 3, padding=1, bias=bias)


class MemBlock(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.conv1, self.conv2, self.conv3 = conv3(2 * n, n), conv3(n, n), conv3(n, n)

    def forward(self, x, past):
        h = F.relu(self.conv1(torch.cat([x, past], 1)))
        h = F.relu(self.conv2(h))
        return F.relu(self.conv3(h) + x)


class DecBlock(nn.Module):
    def __init__(self, n, n_out, t_stride):
        super().__init__()
        self.stride = t_stride
        self.mem_blocks = nn.ModuleList([MemBlock(n) for _ in range(3)])
        self.time_grow = nn.Conv2d(n, n * t_stride, 1, bias=False)
        self.conv_out = conv3(n, n_out, bias=False)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = conv3(LATENT_C, N_F[0])
        self.blocks = nn.ModuleList([DecBlock(N_F[b], N_F[b + 1], 2 if TIME_UP[b] else 1) for b in range(3)])
        self.conv_out = conv3(N_F[3], 3 * PATCH * PATCH)
        self.t_up = 2 ** sum(TIME_UP)
        self.trim = self.t_up - 1

    # ---- batched (parallel over time): x [T, C, H, W]
    def forward_batched(self, x):
        x = F.relu(self.conv_in(torch.tanh(x / 3) * 3))
        for blk in self.blocks:
            for mb in blk.mem_blocks:
                past = torch.cat([torch.zeros_like(x[:1]), x[:-1]], 0)
                x = mb(x, past)
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            T, C, H, W = x.shape
            x = blk.time_grow(x).reshape(T * blk.stride, C, H, W)
            x = blk.conv_out(x)
        x = self.conv_out(F.relu(x))
        return F.pixel_shuffle(x, PATCH)            # [T*4, 3, 16H, 16W], pre-clamp, pre-trim

    # ---- sequential (one latent frame at a time; memory = previous input of each MemBlock)
    def stream(self, latents):
        """latents [T, C, H, W]; yields pre-clamp RGB frames [3, 16H, 16W] in order (untrimmed)."""
        mem = {}

        def run(stage, x):                          # stage: (block index, step) traversal from block `stage`
            for b in range(stage, 3):
                blk = self.blocks[b]
                for m, mb in enumerate(blk.mem_blocks):
                    past = mem.get((b, m))
                    mem[(b, m)] = x
                    x = mb(x, torch.zeros_like(x) if past is None else past)
                x = F.interpolate(x, scale_factor=2, mode="nearest")
                C = x.shape[1]
                y = blk.time_grow(x)
                if blk.stride > 1:
                    for k in range(blk.stride):     # frame k uses output channels [k*C, (k+1)*C)
                        yield from tail(b, blk.conv_out(y[:, k * C:(k + 1) * C]))
                    return
                x = blk.conv_out(y)
            yield F.pixel_shuffle(self.conv_out(F.relu(x)), PATCH)[0]

        def tail(b, x):
            if b == 2:
                yield F.pixel_shuffle(self.conv_out(F.relu(x)), PATCH)[0]
            else:
                yield from run(b + 1, x)

        for t in range(latents.shape[0]):
            x = F.relu(self.conv_in(torch.tanh(latents[t:t + 1] / 3) * 3))
            yield from run(0, x)


def load_decoder(path=WEIGHTS):
    from safetensors.torch import load_file
    sd = load_file(str(path))
    dec = {k[len("decoder."):]: v for k, v in sd.items() if k.startswith("decoder.")}
    ignored = sorted(k for k in sd if not k.startswith("decoder."))
    m = Decoder()
    own = m.state_dict()
    rep = dict(file=str(path), n_tensors=len(sd), decoder_keys=len(dec), ignored_non_decoder=len(ignored),
               ignored_keys=[f"{k} {tuple(sd[k].shape)}" for k in ignored],
               mapping=[f"decoder.{k} {tuple(v.shape)} -> {k} {tuple(own[k].shape) if k in own else 'MISSING'}"
                        for k, v in sorted(dec.items())])
    res = m.load_state_dict(dec, strict=True)
    rep.update(strict_ok=True, missing=list(res.missing_keys), unexpected=list(res.unexpected_keys),
               n_params=sum(p.numel() for p in m.parameters()))
    return m.eval(), rep


def latent_to_ntchw(lat):
    lat = torch.as_tensor(lat).float()
    assert lat.shape[:2] == (1, LATENT_C), lat.shape
    return lat[0].permute(1, 0, 2, 3).contiguous()        # [T, 48, H, W]


def rng_stats(x):
    x = x.double()
    return dict(min=float(x.min()), max=float(x.max()), mean=float(x.mean()), frac_lt_0=float((x < 0).double().mean()),
                frac_lt_m02=float((x < -0.2).double().mean()), frac_gt_1=float((x > 1).double().mean()),
                nonfinite=int((~torch.isfinite(x)).sum()))


def to_uint8(fr, range01):
    """fr [3,H,W] pre-clamp -> uint8 HxWx3 RGB."""
    y = fr.clamp(0, 1) if range01 else (fr.clamp(-1, 1) + 1) / 2
    return (y * 255).round().byte().permute(1, 2, 0).numpy()


def decode_frames(m, lat, range01=True):
    """Sequential decode; returns uint8 [4T-3, H, W, 3] RGB, pre-clamp stats, seconds."""
    x = latent_to_ntchw(lat)
    t0 = time.time()
    frames, acc = [], dict(min=1e9, max=-1e9, s=0.0, n=0, lt0=0, gt1=0, ltm02=0, nonfinite=0)
    for k, fr in enumerate(m.stream(x)):
        if k < m.trim:
            continue
        acc["min"], acc["max"] = min(acc["min"], float(fr.min())), max(acc["max"], float(fr.max()))
        acc["s"] += float(fr.double().sum()); acc["n"] += fr.numel()
        acc["lt0"] += int((fr < 0).sum()); acc["gt1"] += int((fr > 1).sum()); acc["ltm02"] += int((fr < -0.2).sum())
        acc["nonfinite"] += int((~torch.isfinite(fr)).sum())
        frames.append(to_uint8(fr, range01))
    dt = time.time() - t0
    st = dict(min=acc["min"], max=acc["max"], mean=acc["s"] / acc["n"], frac_lt_0=acc["lt0"] / acc["n"],
              frac_lt_m02=acc["ltm02"] / acc["n"], frac_gt_1=acc["gt1"] / acc["n"], nonfinite=acc["nonfinite"])
    return np.stack(frames), st, dt


def sheet(frames, idx, cols, width=1664, label=True):
    import cv2
    tw = width // cols
    th = round(frames.shape[1] * tw / frames.shape[2])
    rows = (len(idx) + cols - 1) // cols
    out = np.zeros((rows * th, cols * tw, 3), np.uint8)
    for j, i in enumerate(idx):
        im = cv2.resize(frames[i], (tw, th), interpolation=cv2.INTER_AREA)
        if label:
            cv2.putText(im, f"{i}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        r, c = divmod(j, cols)
        out[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = im
    return out


def save_png(path, rgb):
    import cv2
    assert cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)), path


def cmd_check(a):
    m, rep = load_decoder()
    for line in rep["mapping"]:
        print(line)
    print("ignored:", len(rep["ignored_keys"]), "strict_ok:", rep["strict_ok"], "params:", rep["n_params"], flush=True)
    lat = np.load(a.latent)
    x = latent_to_ntchw(lat)[:a.frames]
    t0 = time.time()
    bat = m.forward_batched(x)
    tb = time.time() - t0
    t0 = time.time()
    seq = torch.stack(list(m.stream(x)))
    ts = time.time() - t0
    rep["seq_vs_batched"] = dict(latent_frames=a.frames, out_frames=int(seq.shape[0]), shape=list(seq.shape),
                                 max_abs_diff=float((seq - bat).abs().max()), max_abs=float(bat.abs().max()),
                                 batched_s=round(tb, 2), sequential_s=round(ts, 2))
    rep["preclamp_first_frames"] = rng_stats(seq[m.trim:])
    print(json.dumps({k: v for k, v in rep.items() if k not in ("mapping", "ignored_keys")}, indent=1), flush=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))


def cmd_decode(a):
    import cv2
    t0 = time.time()
    m, rep = load_decoder()
    tl = time.time() - t0
    frames, st, dt = decode_frames(m, np.load(a.latent), range01=not a.pm1)
    pre = Path(a.prefix)
    pre.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    H, W = frames.shape[1:3]
    mp4 = str(Path(str(pre) + ".mp4").resolve())
    codec = None
    for cc in ("mp4v", "avc1"):        # this cv2 build has no ffmpeg: mp4v cannot open, AVFoundation avc1 can
        vw = cv2.VideoWriter(mp4, cv2.VideoWriter_fourcc(*cc), a.fps, (W, H))
        if vw.isOpened():
            codec = cc
            break
    assert codec, "VideoWriter failed to open with mp4v and avc1"
    for fr in frames:
        vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    vw.release()
    cap = cv2.VideoCapture(mp4)          # read back: frame count and fidelity of the first frames
    back, errs = 0, []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        if back < len(frames):
            errs.append(float(np.abs(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.int16) - frames[back]).mean()))
        back += 1
    cap.release()
    n = len(frames)
    idx = [int(round(v)) for v in np.linspace(0, n - 1, 12)]
    save_png(str(pre) + "_sheet.png", sheet(frames, idx, 4))
    for nm, i in (("first", 0), ("mid", n // 2), ("last", n - 1)):
        save_png(f"{pre}_frame_{nm}.png", frames[i])
    tw = time.time() - t0
    # temporal: mean abs difference between consecutive frames (0..255)
    d = np.abs(np.diff(frames.astype(np.int16), axis=0)).mean(axis=(1, 2, 3))
    info = dict(latent=a.latent, frames=n, size=[int(W), int(H)], fps=a.fps, load_s=round(tl, 2), decode_s=round(dt, 2),
                write_s=round(tw, 2), preclamp=st, mp4=mp4, codec=codec, mp4_bytes=Path(mp4).stat().st_size,
                mp4_readback_frames=back, mp4_readback_mae_0_255=float(np.mean(errs)) if errs else None, range="[0,1] clamp" if not a.pm1 else "[-1,1] clamp",
                sheet_frames=idx, consecutive_frame_absdiff=dict(mean=float(d.mean()), max=float(d.max()),
                                                                 argmax=int(d.argmax())),
                pixel_mean_rgb=[float(v) for v in frames.reshape(-1, 3).mean(0)])
    Path(str(pre) + "_decode.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


def cmd_compare(a):
    m, _ = load_decoder()
    fa, sa, _ = decode_frames(m, np.load(a.a))
    fb, sb, _ = decode_frames(m, np.load(a.b))
    n = len(fa)
    idx = [0, n // 3, 2 * n // 3, n - 1]
    diff = np.clip(np.abs(fa.astype(np.int16) - fb.astype(np.int16)) * 4, 0, 255).astype(np.uint8)
    rows = [sheet(f, idx, 4) for f in (fa, fb, diff)]
    save_png(a.out, np.concatenate(rows, 0))
    fa_f, fb_f = fa.astype(np.float64) / 255, fb.astype(np.float64) / 255
    mse = float(((fa_f - fb_f) ** 2).mean())
    info = dict(a=a.a, b=a.b, rows=a.labels.split(",") + ["|a-b| x4"], frames=idx,
                pixel_mae_0_255=float(np.abs(fa.astype(np.int16) - fb.astype(np.int16)).mean()),
                psnr_db=float(10 * np.log10(1 / mse)) if mse > 0 else None, preclamp_a=sa, preclamp_b=sb)
    Path(a.out).with_suffix(".json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("check")
    c.add_argument("--latent", required=True)
    c.add_argument("--frames", type=int, default=3)
    c.add_argument("--out", required=True)
    c = sp.add_parser("decode")
    c.add_argument("--latent", required=True)
    c.add_argument("--prefix", required=True)
    c.add_argument("--fps", type=int, default=24)
    c.add_argument("--pm1", action="store_true", help="treat decoder output as [-1,1] instead of [0,1]")
    c = sp.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--labels", default="PyTorch,CoreML")
    c.add_argument("--out", required=True)
    a = ap.parse_args()
    {"check": cmd_check, "decode": cmd_decode, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
