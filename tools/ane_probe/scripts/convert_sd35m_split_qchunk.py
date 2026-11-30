#!/usr/bin/env python3
"""Convert a (distilled) Stable Diffusion 3.5 Medium transformer (diffusers SD3Transformer2DModel,
MMDiT-X: dual attention in blocks 0..12, RMS qk-norm) into split Core ML stages with the SD3M
stage contract used by the MCL app / sd3-ane-cli:

  MultiModalDiffusionTransformerConditioning : pooled_text_embeddings [1,2048,1,1], timestep [1]
                                               -> modulation_inputs [1,1536]
  MultiModalDiffusionTransformerStage0       : latent_image_embeddings [1,16,L,L],
                                               token_level_text_embeddings [1,4096,1,154],
                                               modulation_inputs [1,1536]
                                               -> latent_image_embeddings_out [1,N,1536],
                                                  token_level_text_embeddings_out [1,154,1536]
  MultiModalDiffusionTransformerStage{k}     : (k = 1..24) transformer block k-1, same in/out names;
                                               Stage24 (block 23, context_pre_only) adds
                                               norm_out/proj_out/unpatchify -> noise_pred [1,16,L,L]

No reseed_image_bias input (the Swift side filters features by the model's input names).

Per stage: exact attention with queries split into --q-chunks pieces on BOTH attentions (joint attn
and the image-only attn2 of dual blocks), RMSNorm of q/k rewritten with x*x (MulRMS; diffusers'
x.pow(2) converts to an op that is inaccurate on the ANE) or the max-normalised variant (--rms
maxnorm, optionally only for some stages via --maxnorm-stages), FLOAT16 compute, iOS18 mlprogram,
fp16 I/O like the SD3M folders, optional int8 linear-symmetric weights, compiled to .mlmodelc.

Weights are read per stage from the safetensors shards (safe_open, lazy) so the whole model is never
resident. Resumable: a stage whose compiled .mlmodelc already exists in --compile-into is skipped.

Example:
  python convert_sd35m_split_qchunk.py --student checkpoints/sd35m_student_ckpt2000/student \
      --latent 64 -o sd35m_build_512/pkg --compile-into coremlsd35m_4step_512 --int8
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_block_sd35 import JointProc, SelfProc, MulRMS, MaxNormRMS  # noqa: E402

TXT_TOKENS = 154
DIM, HEADS, HEAD_DIM = 1536, 24, 64
NUM_LAYERS = 24
DUAL = set(range(13))
PREFIX = "MultiModalDiffusionTransformer"


# ----------------------------------------------------------------------------------- weights
class ShardedWeights:
    def __init__(self, student: Path):
        self.root = student
        self.map = json.loads((student / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]

    def load(self, prefix: str) -> dict[str, torch.Tensor]:
        from safetensors import safe_open
        by_file: dict[str, list[str]] = {}
        for k, f in self.map.items():
            if k.startswith(prefix):
                by_file.setdefault(f, []).append(k)
        out = {}
        for f, keys in by_file.items():
            with safe_open(str(self.root / f), framework="pt") as h:
                for k in keys:
                    out[k[len(prefix):]] = h.get_tensor(k).float()
        assert out, f"no tensors with prefix {prefix}"
        return out


def load_into(module: nn.Module, sd: dict[str, torch.Tensor], what: str):
    res = module.load_state_dict(sd, strict=False)
    assert not res.missing_keys and not res.unexpected_keys, (what, res)


# ----------------------------------------------------------------------------------- modules
def build_conditioning(w: ShardedWeights):
    from diffusers.models.embeddings import CombinedTimestepTextProjEmbeddings
    m = CombinedTimestepTextProjEmbeddings(embedding_dim=DIM, pooled_projection_dim=2048)
    load_into(m, w.load("time_text_embed."), "time_text_embed")
    return m.float().eval()


def build_patch_embed(w: ShardedWeights):
    from diffusers.models.embeddings import PatchEmbed
    m = PatchEmbed(height=128, width=128, patch_size=2, in_channels=16, embed_dim=DIM, pos_embed_max_size=384)
    load_into(m, w.load("pos_embed."), "pos_embed")
    return m.float().eval()


def build_context_embedder(w: ShardedWeights):
    m = nn.Linear(4096, DIM)
    load_into(m, w.load("context_embedder."), "context_embedder")
    return m.float().eval()


def build_block(w: ShardedWeights, i: int):
    from diffusers.models.attention import JointTransformerBlock
    blk = JointTransformerBlock(dim=DIM, num_attention_heads=HEADS, attention_head_dim=HEAD_DIM,
                                context_pre_only=(i == NUM_LAYERS - 1), qk_norm="rms_norm",
                                use_dual_attention=(i in DUAL))
    load_into(blk, w.load(f"transformer_blocks.{i}."), f"block {i}")
    return blk.float().eval()


def build_final(w: ShardedWeights):
    from diffusers.models.normalization import AdaLayerNormContinuous
    norm_out = AdaLayerNormContinuous(DIM, DIM, elementwise_affine=False, eps=1e-6)
    load_into(norm_out, w.load("norm_out."), "norm_out")
    proj_out = nn.Linear(DIM, 2 * 2 * 16)
    load_into(proj_out, w.load("proj_out."), "proj_out")
    return norm_out.float().eval(), proj_out.float().eval()


class ClampTanhGELU(nn.Module):
    """Exact tanh-GELU with the cubic evaluated on clamp(x, -10, 10): for |x| >= 10 the tanh argument
    is >= 43 so tanh == +-1 exactly and the result equals the stock formula, but x^3 cannot overflow
    fp16 (|x| > ~40 -> inf). Replaces diffusers GELU(approximate='tanh') (proj + F.gelu)."""

    def __init__(self, src):
        super().__init__()
        self.proj = src.proj

    def forward(self, x):
        h = self.proj(x)
        c = h.clamp(-10.0, 10.0)
        return 0.5 * h * (1.0 + torch.tanh(0.7978845608028654 * (c + 0.044715 * c * c * c)))


def use_clamp_gelu(blk):
    for ff in [blk.ff, getattr(blk, "ff_context", None)]:
        if ff is not None:
            assert getattr(ff.net[0], "approximate", None) == "tanh", type(ff.net[0])
            ff.net[0] = ClampTanhGELU(ff.net[0])


class ScaledLinear(nn.Module):
    """y = (W (x / s)) * s + b : same maths, but every partial sum of the dot product is s times
    smaller, so an fp16 accumulator cannot overflow on rows with large activations."""

    def __init__(self, src: nn.Linear, s: float):
        super().__init__()
        self.weight, self.bias, self.s = src.weight, src.bias, float(s)

    def forward(self, x):
        y = torch.nn.functional.linear(x * (1.0 / self.s), self.weight) * self.s
        return y + self.bias if self.bias is not None else y


def use_scaled_ff_out(blk, s: float, which=("ff_context",)):
    for name in which:
        ff = getattr(blk, name, None)
        if ff is not None:
            ff.net[2] = ScaledLinear(ff.net[2], s)


def patch_block(blk, q_chunks: int, rms: str):
    """Custom processors (query-chunked exact attention) + ANE-safe RMSNorm on every q/k norm."""
    mode = f"qchunk{q_chunks}" if q_chunks > 1 else "manual"
    blk.attn.set_processor(JointProc(mode))
    cls = {"mul": MulRMS, "maxnorm": MaxNormRMS}[rms]
    for n in ["norm_q", "norm_k", "norm_added_q", "norm_added_k"]:
        src = getattr(blk.attn, n, None)
        if src is not None:
            setattr(blk.attn, n, cls(src))
    if blk.attn2 is not None:
        blk.attn2.set_processor(SelfProc(mode))
        for n in ["norm_q", "norm_k"]:
            src = getattr(blk.attn2, n, None)
            if src is not None:
                setattr(blk.attn2, n, cls(src))
    return blk


class ConditioningStage(nn.Module):
    def __init__(self, tte):
        super().__init__()
        self.time_text_embed = tte

    def forward(self, pooled_text_embeddings, timestep):
        return self.time_text_embed(timestep, pooled_text_embeddings.reshape(pooled_text_embeddings.shape[0], -1))


class InputStage(nn.Module):
    def __init__(self, pos_embed, context_embedder):
        super().__init__()
        self.pos_embed = pos_embed
        self.context_embedder = context_embedder

    def forward(self, latent_image_embeddings, token_level_text_embeddings, modulation_inputs):
        txt = token_level_text_embeddings.squeeze(2).transpose(1, 2)
        # modulation_inputs is part of the SD3M Stage0 contract but unused; keep it alive with a
        # zero-weight term so the converter does not drop the input.
        img = self.pos_embed(latent_image_embeddings) + 0.0 * modulation_inputs[:, None, :1]
        return img, self.context_embedder(txt)


class BlockStage(nn.Module):
    def __init__(self, blk, final=None, latent: int = 64):
        super().__init__()
        self.block = blk
        self.final = final is not None
        if final is not None:
            self.norm_out, self.proj_out = final
        self.latent = latent

    def forward(self, latent_image_embeddings, token_level_text_embeddings, modulation_inputs,
                reseed_image_bias=None):
        txt, img = self.block(hidden_states=latent_image_embeddings,
                              encoder_hidden_states=token_level_text_embeddings, temb=modulation_inputs)
        if not self.final:
            return img, txt
        if reseed_image_bias is not None:
            # ReSeed: per-channel bias on the last block's image output (first sampler step only;
            # the runtime passes zeros for later steps). Same contract as the SD3M ReSeed folders.
            img = img + reseed_image_bias[:, None, :]
        x = self.proj_out(self.norm_out(img, modulation_inputs))
        g = self.latent // 2
        x = x.reshape(x.shape[0], g, g, 2, 2, 16)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(x.shape[0], 16, self.latent, self.latent)


# ----------------------------------------------------------------------------------- convert
def convert(module, inputs: dict, output_names: list[str], pkg: Path, int8: bool, fp32: bool = False):
    import coremltools as ct
    module = module.eval()
    ex = tuple(inputs.values())
    with torch.no_grad():
        traced = torch.jit.trace(module, ex, strict=False)
    t0 = time.time()
    io_dtype = np.float32 if fp32 else np.float16
    ml = ct.convert(
        traced,
        inputs=[ct.TensorType(name=n, shape=t.shape, dtype=io_dtype) for n, t in inputs.items()],
        outputs=[ct.TensorType(name=n, dtype=io_dtype) for n in output_names],
        minimum_deployment_target=ct.target.iOS18,
        compute_units=ct.ComputeUnit.ALL,
        compute_precision=ct.precision.FLOAT32 if fp32 else ct.precision.FLOAT16,
        convert_to="mlprogram",
        skip_model_load=True,
    )
    t_conv = time.time() - t0
    if int8:
        cfg = ct.optimize.coreml.OptimizationConfig(
            global_config=ct.optimize.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8"))
        ml = ct.optimize.coreml.linear_quantize_weights(ml, config=cfg)
    if pkg.exists():
        shutil.rmtree(pkg)
    pkg.parent.mkdir(parents=True, exist_ok=True)
    ml.save(str(pkg))
    print(f"[convert] {pkg.name} ct.convert {t_conv:.1f}s total {time.time() - t0:.1f}s", flush=True)
    del traced, ml
    gc.collect()


def compile_pkg(pkg: Path, dst_dir: Path, name: str):
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"{name}.mlmodelc"
    tmp = dst_dir / f"{pkg.stem}.mlmodelc"
    t0 = time.time()
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), str(dst_dir)], check=True,
                   stdout=subprocess.DEVNULL)
    if tmp != dst:
        if dst.exists():
            shutil.rmtree(dst)
        tmp.rename(dst)
    print(f"[compile] {dst} {time.time() - t0:.1f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", type=Path, required=True, help="diffusers transformer dir (index + shards)")
    ap.add_argument("--latent", type=int, default=64, help="latent side: 64 = 512px, 128 = 1024px")
    ap.add_argument("--q-chunks", type=int, default=16)
    ap.add_argument("--rms", choices=["mul", "maxnorm"], default="mul")
    ap.add_argument("--maxnorm-stages", default="", help="comma list of block stages (1..24) that use MaxNormRMS")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--gelu", choices=["stock", "clamp"], default="stock",
                    help="clamp: exact tanh-GELU with the cubic on clamp(x,-10,10) (ANE-safe)")
    ap.add_argument("--ff-out-scale", type=float, default=1.0,
                    help="pre-scale the FFN down-projection input by 1/s and the output by s (fp16 accumulator safety)")
    ap.add_argument("--ff-out-scale-which", default="ff_context", help="comma list of ff,ff_context")
    ap.add_argument("--ff-out-scale-stages", default="", help="block stages (1..24) to apply it to (default: all)")
    ap.add_argument("--conditioning-fp32", action="store_true",
                    help="build Conditioning with FLOAT32 compute + fp32 I/O (runs on CPU)")
    ap.add_argument("--final-bias-input", action="store_true",
                    help="last stage takes reseed_image_bias [1,1536], added to the last block's image output (ReSeed)")
    ap.add_argument("--only", default="", help="comma list: cond,0,1,...,24 (default: all)")
    ap.add_argument("--force", action="store_true", help="rebuild even if the compiled model exists")
    ap.add_argument("--name-suffix", default="", help="suffix for package/compiled names (variants)")
    ap.add_argument("-o", "--output-dir", type=Path, required=True, help="mlpackage dir")
    ap.add_argument("--compile-into", type=Path, required=True)
    args = ap.parse_args()

    w = ShardedWeights(args.student)
    L = args.latent
    n_img = (L // 2) ** 2
    only = [s.strip() for s in args.only.split(",") if s.strip()]
    jobs = only or ["cond"] + [str(i) for i in range(NUM_LAYERS + 1)]
    maxnorm = {int(s) for s in args.maxnorm_stages.split(",") if s.strip()}
    ff_scale_stages = {int(s) for s in args.ff_out_scale_stages.split(",") if s.strip()} or set(range(1, 25))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(0)

    for job in jobs:
        name = (f"{PREFIX}Conditioning" if job == "cond" else f"{PREFIX}Stage{job}") + args.name_suffix
        dst = args.compile_into / f"{name}.mlmodelc"
        if dst.exists() and not args.force:
            print(f"[skip] {dst.name} exists", flush=True)
            continue
        pkg = args.output_dir / f"{name}.mlpackage"
        t0 = time.time()
        if job == "cond":
            module = ConditioningStage(build_conditioning(w))
            inputs = {"pooled_text_embeddings": torch.randn(1, 2048, 1, 1, generator=g),
                      "timestep": torch.tensor([750.0])}
            convert(module, inputs, ["modulation_inputs"], pkg, args.int8, fp32=args.conditioning_fp32)
        elif job == "0":
            module = InputStage(build_patch_embed(w), build_context_embedder(w))
            inputs = {"latent_image_embeddings": torch.randn(1, 16, L, L, generator=g),
                      "token_level_text_embeddings": torch.randn(1, 4096, 1, TXT_TOKENS, generator=g),
                      "modulation_inputs": torch.randn(1, DIM, generator=g)}
            convert(module, inputs, ["latent_image_embeddings_out", "token_level_text_embeddings_out"], pkg, args.int8)
        else:
            k = int(job)
            i = k - 1
            rms = "maxnorm" if k in maxnorm else args.rms
            blk = patch_block(build_block(w, i), args.q_chunks, rms)
            if args.gelu == "clamp":
                use_clamp_gelu(blk)
            if args.ff_out_scale > 1 and k in ff_scale_stages:
                use_scaled_ff_out(blk, args.ff_out_scale, tuple(args.ff_out_scale_which.split(",")))
            final = build_final(w) if i == NUM_LAYERS - 1 else None
            module = BlockStage(blk, final, L)
            inputs = {"latent_image_embeddings": torch.randn(1, n_img, DIM, generator=g),
                      "token_level_text_embeddings": 0.1 * torch.randn(1, TXT_TOKENS, DIM, generator=g),
                      "modulation_inputs": torch.randn(1, DIM, generator=g)}
            if final is not None and args.final_bias_input:
                inputs["reseed_image_bias"] = torch.zeros(1, DIM)
            outs = ["noise_pred"] if final is not None else ["latent_image_embeddings_out",
                                                               "token_level_text_embeddings_out"]
            print(f"[build] stage {k} = block {i} dual={i in DUAL} context_pre_only={i == NUM_LAYERS - 1} rms={rms} "
                  f"q_chunks={args.q_chunks} latent={L}", flush=True)
            convert(module, inputs, outs, pkg, args.int8)
        del module
        gc.collect()
        compile_pkg(pkg, args.compile_into, name)
        print(f"[stage] {name} done in {time.time() - t0:.1f}s", flush=True)
    print("[convert] done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
