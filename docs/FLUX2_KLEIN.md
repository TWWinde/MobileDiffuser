# FLUX.2 Klein 4B on the Apple Neural Engine

FLUX.2 Klein (4B, 4-step distilled) runs in the app with every component as static-shape Core ML
stages on the ANE. One stage is loaded, run and released at a time.

| Part | Conversion | Stages |
| --- | --- | --- |
| Text encoder (Qwen3-4B) | first 27 of 36 layers, 3 per stage, INT8, 256 tokens | `TextStage0..8` |
| Denoiser (dim 3072) | one block per stage, INT8, exact query-chunked attention | `Embed`, `Double0..4`, `Single0..19`, `Final` |
| VAE decoder | 64x64x32 latent tile -> 512x512, chunked mid-block attention | `KleinVAEDecoder` |

Swift pipeline: `ml-stable-diffusion/swift/StableDiffusion/pipeline/Flux2KleinPipeline.swift`.

## Measurements (iPhone 15 Pro, iOS 18.5, 1024 x 1024, 4 steps, in the app)

| Phase | First run | Warm |
| --- | ---: | ---: |
| Text encoding | 46.9 s | 1.7 s |
| Denoising | 208.9 s | 34.3-38.3 s |
| VAE (3x3 tiles) | 7.7 s | 4.5 s |
| Total | ~264 s | ~41-45 s |

The first run includes ~194 s of one-time ANE compilation (37 stages; first-run column measured
before the RoPE and split-linear changes below, compile time per block is unchanged). App memory
stays around 220-230 MB. Single-stage probes: text stage 23 ms, single block 292 ms isolated,
VAE tile 327 ms; all ops on the ANE.

512 x 512, 4 steps, warm, in the app: ~12.5 s (text 1.7 s, denoise 10.1-10.3 s, VAE 0.5 s), measured
before the split-linear change (on the Mac that change takes 512 denoising from 6.1 s to 4.2 s). The 2-step option runs the same
4-step weights on a 2-step schedule.

## Fast mode: low-resolution start, high-resolution finish

A full 1024 step costs ~9 s on the phone, a 512 step ~2.5 s. The app's default for Klein at 1024
("Fast (512 → 1024)") runs the first 3 steps of the 512 schedule on the 512 stages, upsamples the
clean-image estimate x2 (bicubic, in the unpatchified VAE latent space), re-noises it to the sigma where
the last 1024 step starts (0.767), and runs only that last step on the 1024 stages. No retraining, no
new conversion — both stage sets already exist.

| Mode (iPhone 15 Pro, warm, in the app) | Text | Denoise | VAE | Total |
| --- | ---: | ---: | ---: | ---: |
| Full 1024, 4 steps | 1.7 s | 34.3-38.3 s | 4.5-4.8 s | ~41-45 s |
| Fast (3 x 512 + 1 x 1024) | 1.7 s | 16.3-16.7 s | 4.2-4.5 s | ~22.5 s |

Checked by eye on three prompts against full 1024 (sharp, no repeated texture, neon lettering
correct); not a systematic evaluation. The composition comes from the 512 steps, so a seed does not
give the same image as full 1024. The first fast run also compiles the 512 stages (once).

Other measured engineering points:

- The next stage is loaded on a background queue while the current one runs (two stages resident);
  load wait per image drops to ~0.1 s.
- Stage outputs are already float16; passing them on costs nothing.
- Running a stage right after a *different* stage costs ~50-90 ms more than repeating the same one
  (533 ms vs 587-617 ms for a 1024 single block), even with both resident: an ANE model-switch cost
  that comes with one block per stage. Keeping six 1024 stages resident gets the app killed.

## What needed care

- **Text length.** Klein pads prompts to 512 tokens; 256 gives visually equivalent images
  (LPIPS 0.15 vs 512) and makes every block cheaper.
- **Qwen3 in fp16.** From layer 6 on, the first token carries a ~1.6e4 activation. Its square
  overflows half precision, so RMSNorm divides by the per-token max |x| first, and the MLP scales the
  product by 1/32 before `down_proj` and by 32 after it; without the latter the ANE (not the CPU)
  returns inf.
- **Hidden states.** The prompt embedding is the concatenation of the hidden states after layers
  9 / 18 / 27, so layers 28-36 are never converted.
- **Tokenizer.** swift-transformers 0.1.8 has no `Qwen2Tokenizer` entry (loaded as generic BPE), wants
  merges as `"a b"` strings, and mis-splits a special token that follows an emoji; the chat template
  is therefore encoded as prefix+prompt and suffix separately. Token ids match the Python tokenizer.
- **ANE compiler stalls.** A stalled `ANECompilerService` makes later loads hang until the iPhone is
  rebooted; the same stage compiled normally afterwards.

Numerics on the Mac ANE: Core ML denoiser vs PyTorch LPIPS 0.10-0.20 over three prompts (INT8 + fp16);
Core ML text embeddings change the image by LPIPS ~0.11; the Swift pipeline matches the Python chain
(LPIPS 0.0002).

## Converting

```bash
S=tools/ane_probe/scripts; M=checkpoints/flux2-klein-4b; O=coreml_flux2_klein_1024
python $S/convert_flux2_klein_split.py --model $M --res 1024 --txt 256 --q-chunks 16 --int8 -o build --compile-into $O
python $S/convert_qwen3_split.py       --model $M --txt 256 --int8 --embeddings -o build --compile-into $O
python $S/convert_flux2_vae.py         --model $M --compile-into $O
cp $M/tokenizer/tokenizer.json $M/tokenizer/tokenizer_config.json $O/
# 512: denoiser only (--res 512 --q-chunks 3 into coreml_flux2_klein_512); text encoder, VAE and
# tokenizer are looked up in the sibling coreml_flux2_klein_1024 folder.
```

Mac checks (one stage resident at a time, with a memory watchdog — loading all stages at once
together with PyTorch exhausts a 24 GB Mac):

```bash
python $S/run_flux2_klein_lowmem.py denoise --model $M --coreml $O --embeds embeds.pt --prompt 0 --out out
python $S/run_flux2_klein_lowmem.py decode  --model $M --prompt 0 --out out
swift run -c release --package-path tools/sd3_ane_cli sd3-ane-cli --klein 1 --resources $O --prompt "..." --out out.png
```

Prebuilt folders are on Hugging Face (`coreml_flux2_klein_1024/`, `coreml_flux2_klein_512/`).
FLUX.2 Klein 4B and Qwen3-4B are Apache-2.0.

## RoPE layout: where a third of the block time went

Cost breakdown of one 1024 single-stream block on the ANE (Mac M4 Pro, INT8, `attn_probe.py`):
linear layers ~136 ms, rotary position embedding ~116 ms, q/k RMSNorm ~7 ms, attention itself ~91 ms
(softmax ~63, Q.K^T ~13, P.V ~15). The diffusers RoPE stores (real, imag) pairs interleaved along the
head dimension, so the rotation needs a rank-5 reshape / unbind / stack, which is slow on the ANE.

The converter now uses a half-split layout (`--rope-layout half`, the default): the head dimensions
of q and k are permuted to [all real | all imag]. Both get the same permutation, so q.k is unchanged;
the permutation is folded into the q/k projection rows, the RMSNorm weights and the columns of the
cos/sin tables, and the rotation becomes `x*cos + cat(-x_imag, x_real)*sin`. No extra parameters, no
Swift change (the app just reads `rope_cos.bin` / `rope_sin.bin`).

| 1024 block, real weights | Interleaved | Half-split |
| --- | ---: | ---: |
| Single, Mac M4 Pro | 353 ms | 240 ms |
| Double, Mac M4 Pro | 346 ms | 226 ms |
| Single, iPhone 15 Pro | 558 ms | 380 ms |
| Double, iPhone 15 Pro | 501 ms | 341 ms |

PyTorch fp32 relative difference between the layouts is 1e-7 (`check_rope_half.py`); images from
the two stage sets differ by LPIPS 0.001-0.002. In the app (iPhone 15 Pro, warm): full 1024
~77 s -> ~53 s, fast mode ~33 s -> ~25 s. Block stages and cos/sin tables of the two layouts must not
be mixed; `flux2_klein.json` records `rope_layout`.

## Split linears: wide tensors, not FLOPs

After the RoPE change the linear part was the largest share of a block (198 of 378 ms on the phone).
Most of that was not arithmetic. A single-stream block fuses its projections: one linear produces
q, k, v and both SwiGLU inputs (3072 -> 27648, about 240 MB of fp16 activations at 1024, then split
five ways), and the output projection runs on a 12288-wide concat of the attention result and the
MLP activations. The ANE is slow on such wide intermediates.

The converter now writes every piece as its own 3072-wide linear (`--linear-layout split`, the
default): q, k, v and each third of the two SwiGLU inputs get a linear with the corresponding rows
of the fused weight; the output projection is applied per piece (the corresponding columns) and
summed, so nothing is concatenated or split. Double-stream blocks get the same treatment for their
feed-forward layers. Same maths, same parameters, no Swift change.

| 1024 block | Fused | Split |
| --- | ---: | ---: |
| Single, iPhone 15 Pro (random weights) | 378 ms | 292 ms |
| Single, Mac M4 Pro (real weights) | 240 ms | 180 ms |
| Double, Mac M4 Pro (real weights) | 226 ms | 183 ms |

PyTorch fp32 relative difference 6e-7; the INT8 ANE error against PyTorch is slightly lower
(5.4e-3 -> 5.2e-3) because each piece gets its own quantisation scales. For the same reason images
are no longer near-identical to the previous stage set: one 512 comparison gave LPIPS 0.053 (same
composition and sharpness, different fine detail). In the app (iPhone 15 Pro, warm): fast mode
~24.6 s -> ~22.5 s, full 1024 ~53 s -> ~41-45 s (two runs: 40.8 s and 44.5 s).

Partial splits help less (output side only 213 ms, both sides at full width 203 ms, Mac single
block); pieces narrower than 3072 give nothing more; 1x1-convolution layout, token chunking and
dropping the LayerNorm do not help (`linear_probe.py`).

## What is left in attention (experimental, not in the app)

Measured before the split-linear change: with the half-split RoPE, one 1024 single-stream block on
the iPhone 15 Pro takes 378 ms: 198 ms of linear layers and about 180 ms of attention (on the Mac: softmax ~69 ms, Q.K^T ~22 ms, P.V ~9 ms of
a 237 ms block).

**Exact rewrites: nothing left.** All of these give the same result and none is faster on the ANE
(Mac M4 Pro, 1024 single block, baseline 237 ms): softmax over a transposed score layout 315 ms,
keys on the channel axis 269 ms, rank-3 tensors 240 ms, heads in 2 / 4 groups 242 / 247 ms, 12 / 24
query chunks 271 / 254 ms, softmax unrolled into exp + P.V + late divide 230 ms (not overflow-safe;
with a max subtraction 257 ms). The remaining cost is the exponential over ~455 M scores per block.

**Fewer keys (changes the result).** Converted with real weights
(`convert_flux2_klein_split.py --attn <mode>`, experimental) and used only for the last 1024 step
of fast mode, all 25 blocks, six prompts, same seeds, compared with exact attention:

| Variant | iPhone block | LPIPS vs exact | Verdict |
| --- | ---: | ---: | --- |
| exact | 378 ms | — | — |
| `kv2c`: image K/V 2x2 average-pooled, +log 4 bias | 256 ms | 0.16-0.35 | visibly blurry, text ghosted — rejected |
| `focal_w16_p4`: per 4-row strip, full-res keys in a 16-row window, 4x4-pooled keys elsewhere | 302 ms | 0.018-0.063 | looks equivalent |

![Exact vs local-window vs pooled keys](images/klein-attention-approx.webp)

Rows: exact, `focal_w16_p4`, `kv2c`; then 100% crops in the same order. iPhone block times are
from random-weight probes; the in-app effect was not measured. `focal_w16_p4` would take fast mode
from about 24.6 s to an estimated 22.7 s, at the price of a second 3.6 GB set of 1024 block stages
(full 1024 still needs the exact ones), so it is **not adopted**. Even free attention would save
only ~4.5 s of the 1024 step. Checked by eye and LPIPS on six images, not a systematic evaluation.

Scripts: `attn_probe.py` (all variants, random weights), `check_rope_half.py` (`ATTN` hook),
`eval_klein_attn_approx.py` (PyTorch route; never completed, see its docstring).
