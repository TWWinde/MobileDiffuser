# Wan2.2 TI2V-5B on the Neural Engine

Wan2.2 TI2V-5B, with the public three-step FastWan2.2 weights, runs as a text-to-video model in the app:
text encoder (umT5-XXL), denoiser and a tiny decoder (taew2_2), all as static-shape Core ML stages on
the Neural Engine of an iPhone 15 Pro. The output is a 3.4 s clip: 81 frames at 832 x 480, 24 fps,
written as an H.264 MP4. Nothing was retrained or fine-tuned; the released weights are converted as
they are.

| Phase (warm, text prompt -> MP4) | iPhone 15 Pro, in the app | Mac M4 Pro, `sd3-ane-cli` |
| --- | ---: | ---: |
| Text encoder (24 umT5 stages) | 2.9 s | 1.1-1.2 s |
| Denoiser, 3 steps (90 block calls) | 100.5 s (33.0 / 33.3 / 34.2 s) | 54.6-54.7 s |
| Decoder, 81 frames | 0.7 s | 0.35 s |
| MP4 writing | 0.2 s | — |
| Total | 104.5 s | 56 s |
| Memory | about 410 MB peak footprint | about 480 MB peak RSS |

On the phone this is about 110 s per clip (104.5 and 114.2 s in two warm runs). The first run after an
install takes about 20 minutes, once, because all 59 stages are compiled on the phone.

![Four Wan2.2 clips in a 2 x 2 grid: a golden retriever in a sunflower field, a steaming cup of coffee by a window, a red fox in a snowy clearing and a white egret at a misty lake](images/wan22-clips.webp)

The four prompts (top left, top right, bottom left, bottom right):

- "A golden retriever runs through a field of sunflowers at sunset, cinematic lighting, slow motion, shallow depth of field."
- "A cup of hot coffee on a wooden table by a window, steam rising in the morning light, a gentle camera push-in."
- "A red fox walks across a snowy forest clearing at dawn, soft golden light, gentle snowfall, the camera follows slowly."
- "一只白鹭站在清晨的湖边,水面上有薄雾,远处是青山,镜头缓慢推近。" (A white egret stands by a lake in the early
  morning, thin mist on the water, green hills in the distance, the camera slowly pushes in.)

All four were also generated on the phone, with bit-identical frames (see [On the iPhone](#on-the-iphone)).
The animation is scaled to half size; frames 0, 20, 40, 60 and 80 of each clip are in
[images/wan22-frames.webp](images/wan22-frames.webp).

Swift code: `ml-stable-diffusion/swift/StableDiffusion/pipeline/Wan22Pipeline.swift`,
`.../tokenizer/UMT5Tokenizer.swift`, `.../pipeline/MP4VideoWriter.swift`.

## The pipeline

| Stage | Count | Weights | Size per stage | Ops on the ANE |
| --- | ---: | --- | ---: | ---: |
| `T5Layer00..23` (umT5-XXL encoder layers) | 24 | INT8 linears | 192 MB | 68/68 |
| `T5Final` (final RMS norm) | 1 | norm gain | | 14/14 |
| `TextProj` (text projection to width 3072) | 1 | fp16 | | 17/17 |
| `PatchEmbed` | 1 | fp16 | | 3/3 |
| `Block00..29` (transformer blocks) | 30 | INT8 linears | 156 MB | 327/327 |
| `Head` | 1 | fp16 | | 13/13 |
| `TaeDecoder` (taew2_2) | 1 | fp16 | | 139/139 |

All 59 stages are loaded with `.cpuAndNeuralEngine` and compute in fp16. Placement was checked on the
phone with `MLComputePlan` (blocks 0, 15 and 29; umT5 layers 0 and 19). The folder
`coreml_wan22_5b_480x832_81f` is 10.9 GB (10.88 GB, 310 files) plus `tokenizer.json` (16.8 MB); it
includes the token-embedding table (1.05 GB), which is not a Core ML stage.

On the CPU, in plain Swift: tokenisation, the token-embedding lookup, the fp32 running sum of the umT5
residual stream, the sampler arithmetic, RGB8 conversion and MP4 writing. The time-embedding /
modulation vectors for the three fixed timesteps are precomputed at conversion time (`mod_t*.bin`,
`head_t*.bin`).

Stages are loaded, run and released one at a time; the next stage is loaded in the background while the
current one runs (prefetch, as for FLUX.2 Klein).

Model facts used below: 30 blocks, width 3072, FFN width 14336, 24 heads, patch (1, 2, 2); the VAE
stride is (4, 16, 16) with 48 latent channels. The 21 x 30 x 52 latent becomes a token grid of
21 x 15 x 26 = 8,190 tokens. Sampler: 3 steps at timesteps 1000 / 757 / 522 (sigma 1.0 / 0.756757 /
0.521739), no classifier-free guidance. Each step computes x0 = x - sigma * v, then
x = (1 - sigma_next) * x0 + sigma_next * fresh Gaussian noise; the last step returns x0. The model's
native setting is 121 frames at 704 x 1280; 832 x 480 x 81 is not its training resolution.

## Why this model: token count, not parameter count

What decides whether a video DiT fits on the Neural Engine is the number of tokens per block, not the
number of parameters. Random-weight single-block probes on the Mac:

- The smaller Wan2.1 1.3B model has a VAE with stride 8, so the same 81-frame 480 x 832 clip is 32,760
  tokens. That block did not load at all: Core ML crashed while translating a 512-way split, and a
  slice-based variant used 4.8 GB of process memory and was stopped. At 23,296 tokens (61 frames,
  448 x 832) one 1.3B block took 2.7 s, with a first load of 210 s.
- The 5B model, with its stride-16 VAE, needs 8,190 tokens: 0.6 s per block on the Mac.
- 5B at 121 frames, 480 x 832 (12,090 tokens): 1.8 s per block on the Mac with 192 chunks, first load
  148 s. Not pursued.

## Converting the denoiser

One transformer block per Core ML stage, INT8 linear weights, fp16 compute.

**Exact attention in query chunks.** Self-attention over 8,190 tokens is split into 64 query chunks
(about 128 queries each); no stock attention op. The chunk count follows a rule found with random-weight
single-block probes on the Mac: a chunk whose score tensor (heads x queries in the chunk x tokens x
2 bytes) is about 50 MB is fastest; 73-100 MB per chunk is 1.4-2.3 x slower.

| Mac, 8,190 tokens, one block | Time |
| --- | ---: |
| 32 chunks | 1770 ms |
| 64 chunks | 769 ms |
| 96 chunks | 828 ms |
| 128 chunks | 851 ms |
| block without attention | 384 ms |

**FFN split.** The 14336-wide hidden layer of the feed-forward network is written as seven 2048-wide
pieces (the wide-linear rule from [FLUX2_KLEIN.md](FLUX2_KLEIN.md)): 769 -> 608 ms on the Mac
(random weights, 64 chunks).

**Cross-attention over padded text.** Wan pads the text to 512 rows. After the text projection every
padding row is the same vector, so for a 29-token prompt 483 of the 512 rows are identical. On the
Neural Engine cross-attention over many identical rows was inaccurate: with real weights the block-0
output was off by 1.63e-2 (relative error against PyTorch fp32), and the cross-attention branch alone by
17.9 % of its own contribution. With random text instead of padding the error was 23 x smaller. Our
reading, not proven: the softmax sum and the weighted sum are accumulated in fp16, and the rounding
errors of identical addends do not cancel.

The fix is exact. The stage takes 256 text rows: the L real rows, **one** padding row, and unused slots.
A bias is added to the attention scores: 0 for the real rows, log(512 - L) for the padding row, -1e4 for
the unused slots. Why this is exact: the 512 - L padding rows share one key k and one value v, so for
every query they contribute (512 - L) * exp(s) to the softmax denominator and (512 - L) * exp(s) * v to
the numerator, where s is their common score. Since (512 - L) * exp(s) = exp(s + log(512 - L)), one row
with score s + log(512 - L) contributes exactly the same; the -1e4 slots contribute exp(-1e4), which is
zero in floating point. With this packing the block-0 error dropped to **2.13e-3** and the
cross-attention branch error to 0.58 %. The 256 rows hold at most 255 tokens including `</s>`, so
prompts are cut at 255 tokens.

**Half-precision guards.** In the PyTorch fp32 reference the per-token sum of squares at the LayerNorm
inputs reaches 4.2e5 in blocks 16-25; the largest fp16 value is 65,504. Wan itself runs these
normalisations in fp32. The stage multiplies the three LayerNorm inputs by 1/16 first (largest sum of
squares afterwards: 1,643) and the q/k RMSNorm inputs by 1/8, with the epsilons scaled to match. Cost:
about 8 ms per block on the Mac; the block-0 error is the same with and without the guards.

Rotary position embedding uses the half-split layout already used for FLUX.2 Klein.

## The text encoder on the Neural Engine

umT5-XXL is 24 layers of about 193 M parameters each (width 4096) plus a 256,384 x 4096 token-embedding
table (1.05 B parameters). In fp32 its residual stream reaches 4e5 in the last layers (prompt dependent),
far above the fp16 range; the official pipeline runs the encoder in bf16. What was needed to run it in
fp16:

- **Layers output only their update.** Each layer is one stage that returns the layer's update divided by
  R = 1024. The app keeps the residual stream itself as an **fp32 running sum on the CPU** and hands the
  next layer an fp16 copy. Letting a stage output the fp16 residual directly costs up to 0.75 % of the
  update in rounding alone, because the residual is much larger than the update.
- **Row scaling.** Rows of the two output projections whose update would exceed the fp16 range get a
  power-of-two factor folded into the INT8 weights and multiplied back by a constant vector (at most 26
  rows of the attention output projection and 68 of the feed-forward output projection in a layer). The
  largest single-layer update is 188,006, the largest residual 411,939.
- **Accumulator scaling.** Inputs of INT8 linear layers are scaled by powers of two so that the Neural
  Engine's integer accumulation stays in range. Measured on this hardware: a sum of |weight x input|
  beyond about 2^21 overflows silently. The T5 RMS norm is evaluated with a per-token scale so that no
  squared value leaves fp16.
- **Embedding table.** INT8 rows with one fp32 scale per row, looked up on the CPU. 322 high-frequency
  rows (punctuation, `</s>`, `<pad>`, ...) are kept in fp16 because INT8 was up to 4.9 % off on them.
- **Text projection** (`TextProj`): GELU written with exp, weights pre-multiplied by powers of two.

Measured accuracy (Mac Neural Engine, which gives the same bits as the phone):

- Every layer, teacher-forced: at most 0.77 % against the Hugging Face fp32 reference (6 prompts).
- End-to-end embedding error over 34 prompts: median 2.5-3 %, maximum 14.1 %. The same network run by
  PyTorch in bf16 (what the official pipeline does): median 2.4-2.7 %, maximum 11.5 %. The Neural Engine
  encoder is within the noise of official bf16 inference.
- Effect on generation (step-1 x0, relative to using the fp32 embedding, 4 prompts): 1.1-3.9 % with the
  Neural Engine embedding, 1.1-2.5 % with the bf16 embedding.
- The encoder is less accurate on `.cpuOnly` than on the Neural Engine (one prompt: 21 % vs 9.2 %
  embedding error against fp32).

The overflow margins were calibrated on 34 prompts. An overflow on another prompt would be silent; the
runner only warns about non-finite values.

## Tokenizer in Swift

The umT5 Unigram tokenizer (256,300 pieces) is reimplemented in Swift with Foundation only
(`UMT5Tokenizer.swift`). It gives the same ids as the Python `T5TokenizerFast` on 80,040 test strings
(70,934 + 9,106: many scripts, random code points, edge cases), each at three truncation settings.

One trap: Swift's `JSONSerialization` drops a leading U+FEFF from strings, which corrupts one tokenizer
piece. `tokenizer.json` is therefore read with `JSONDecoder`, and the tokenizer checks at load time that
the decoder keeps U+FEFF.

## Decoder

The Wan2.2 VAE decoder is replaced by taew2_2, the tiny Wan2.2 decoder of TAEHV (11.4 M parameters). It
is one Core ML model called once per latent frame: each call returns 4 frames and passes 9 memory tensors
to the next call; the first 3 frames are dropped, so 21 latent frames give 81 frames. 81 frames decode in
0.7 s on the phone (0.35 s on the Mac; 12 s for the same decoder in PyTorch on the Mac CPU).

The price is quality: TAEHV's own README reports clearly worse reconstruction for taew2_2 than for the
Wan2.2 VAE (rFVD on DAVIS 113.2 vs 24.4).

## Accuracy

Measured on the Mac M4 Pro Neural Engine against PyTorch fp32:

- Block 0, real weights: relative error 2.13e-3. Blocks 1 / 10 / 20 / 29 fed with the reference input:
  0.23 % / 0.40 % / 0.45 % / 0.18 %.
- First sampler step, 30 blocks free-running, same noise: the error peaks at 2.3 % in blocks 19-20 and is
  0.76 % after block 29; the clean-sample estimate x0 is off by 1.3-1.4 %; decoded frames 50.9 dB PSNR.
- **Steps 2 and 3 were not compared with PyTorch.**
- A full three-step fp16 chain is chaotic at the detail level: two valid pipelines that differ by one
  rounding give the same scene but different fine detail. Runs of the same pipeline are bit-identical.

Quality was checked **by eye on four prompts** (the clips above), plus eight unusual prompts as a sanity
check (single letter, punctuation only, emoji, a 174-token English prompt, mixed scripts, ...). No
benchmark such as VBench was run. Seen: the scenes match the prompts and motion is coherent; small
artefacts remain (a smeared dog tail in some frames, an over-exposed bird in the egret clip). Decoder
and denoiser artefacts were not separated.

![Frames 0, 20, 40, 60 and 80 of the four clips: golden retriever, coffee cup, red fox, egret](images/wan22-frames.webp)

## On the iPhone

iPhone 15 Pro (A17 Pro), iOS 18.5. All 59 stages compile on the phone and run on the Neural Engine.

**Bit-identical to the Mac.** Every output pulled from the phone equals the Mac M4 Pro Neural Engine
output bit for bit: the block-0 output, all 24 umT5 layer states and the final text embedding of 4
prompts, the clean-sample estimate of every step, the final latent and the 81 RGB frames (7 probe-app
runs over 4 prompts, and 3 runs inside the MobileDiffuser app with the same noise). So the accuracy
checks above hold for the phone, and the clips shown are exactly what the phone produces. In practice:
numerics can be validated on a Mac, but operator placement, compilation, timing and heat have to be
checked on the phone. (Scope: these models, M4 Pro vs A17 Pro.)

**Timing.** Warm, in the app, prefetch on: 104.5 s (text 2.9 s, denoiser 100.5 s, decoder 0.7 s, MP4
0.2 s); a second warm run right after it, with another prompt and seed noise, took 114.2 s (steps
35.4 / 37.3 / 37.2 s). One transformer block takes 1.01 s isolated and 1.09-1.22 s (median) inside the
chain; on the Mac 0.59 s. Before any conversion, an extrapolation from single-block timings of the image
models on the phone predicted 26-32 s per forward pass; measured: 33-37 s.

**Thermal.** The probe app without prefetch took 109.0 s from a cool phone; five back-to-back runs took
109.5-117.5 s. The thermal state reached "serious" during the second consecutive run; the slowest run
was about 8 % slower than the cool one. No energy measurement was made.

**First run.** About 20 minutes, once: each of the 30 blocks takes 28-36 s to compile on the phone
(about 16 min in total), the umT5 layers 2.8-6.8 s each (about 80 s); 1319 s in total measured in the
app. The compiled models are not shared between apps, and **re-installing a development build
invalidates them** (the app's data-container path changes), so the 20 minutes are paid again. The Mac
needs about 12 minutes for its first run.

**Foreground only.** In the background compilation and inference slow down or are suspended (one block
load took 420 s). The app keeps the screen awake while it generates and shows a "compiling for the
Neural Engine" hint during the first run.

**Memory and storage.** About 410 MB peak footprint (399-416 MB over the in-app runs). The model files
take 10.9 GB. While all stages were compiled, free space on the phone dropped by about 21 GB more; we
attribute this to the system's compiled-model cache but could not inspect it.

The MP4 written on the phone has 81 frames, 832 x 480, 24 fps, H.264.

## Running it

The Wan2.2 Core ML files are not hosted anywhere. Convert them yourself (next section); the result is the
folder `coreml_wan22_5b_480x832_81f` with `tokenizer.json` (from the model repository's `tokenizer/`
folder) at its root. The pipeline lists the files it needs in `Wan22Pipeline.requiredResourceNames()`.

**macOS command line.** `sd3-ane-cli` runs the same pipeline code as the app:

```bash
swift run -c release --package-path tools/sd3_ane_cli sd3-ane-cli --wan 1 \
  --resources coreml_wan22_5b_480x832_81f --prompt "..." --seed 42 --out clip.mp4
```

Further flags (see `tools/sd3_ane_cli/Sources/sd3-ane-cli/Wan.swift`): `--noise-dir DIR` injects
`noise_init.bin`, `noise_1.bin`, `noise_2.bin` instead of seed noise, `--token-ids FILE` replaces the
tokenizer, `--dump-dir DIR` writes intermediate results, `--stop-after text` runs the text encoder only,
`--prefetch 0` loads every stage synchronously. `--wan 1 --tokenize FILE` only tokenises (one JSON string
per line; it finds `tokenizer.json` through `--resources DIR` or `--tokenizer FILE`), and
`--wan 1 --seed-noise SEED --out DIR` only writes the seed noise. Seeded noise in Swift is not
bit-identical to `torch.randn`; bit-exact comparisons inject the reference noise.

**The app.** Select `Wan2.2 Video`. The app looks for the folder in
`Library/Application Support/MobileDiffuserModels/coreml_wan22_5b_480x832_81f` inside its data
container (then in the app bundle). Copy it there from the Mac, with your device id and bundle
identifier:

```bash
xcrun devicectl device copy to --device <DEVICE_ID> --domain-type appDataContainer \
  --domain-identifier com.example.MobileDiffuser \
  --source coreml_wan22_5b_480x832_81f \
  --destination "Library/Application Support/MobileDiffuserModels/coreml_wan22_5b_480x832_81f"
```

The clip is written to the app's `Documents/wan22_last.mp4`, played in a loop and can be shared.

For headless checks the app reads these launch arguments (`WanLaunchOptions` in
`MobileDiffuser/ContentView.swift`; inert unless present):

| Argument | Effect |
| --- | --- |
| `--wan-autorun` | select Wan2.2 and start one generation as soon as the UI is up |
| `--wan-prompt TEXT` | prompt for that run |
| `--wan-seed N` | noise seed (default random) |
| `--wan-noise-dir DIR` | inject `Documents/DIR/noise_init.bin`, `noise_1.bin`, `noise_2.bin` instead of seed noise |
| `--wan-dump` | debug dump to `Documents/wan22_debug/` |
| `--wan-exit` | `exit(0)` after the run finishes or fails |

```bash
xcrun devicectl device process launch --device <DEVICE_ID> --terminate-existing --console \
  com.example.MobileDiffuser --wan-autorun --wan-prompt "..." --wan-seed 42 --wan-dump --wan-exit
```

## Converting it yourself

This was a staged conversion with a check after every stage, not a one-command build; expect to read the
scripts. It needs an Apple Silicon Mac and Python with PyTorch, diffusers, transformers, safetensors and
coremltools. Sources: `FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers` (transformer, umT5-XXL text
encoder, tokenizer) and `YiYiXu/taew2_2-diffusers` (decoder weights, expected at
`coreml_wan22_5b_480x832_81f/taew2_2/diffusion_pytorch_model.safetensors`). The FastWan2.2 tensors are
read by HTTP range requests straight out of the remote `.safetensors` files (`wan22_http.py`), so the
10 GB transformer file is never stored; small files such as the tokenizer are fetched whole. Heavy steps
run as child processes under a memory and time watchdog (`wan22_watch.py`). The scripts write their
checks to `results/wan22_mac/` and `results/wan_probe/`.

All scripts are in `tools/ane_probe/scripts/`, roughly in the order they were used; each one documents
its subcommands in its module docstring.

| Script | Role |
| --- | --- |
| `wan_probe.py`, `wan_probe_run.swift` | Random-weight single-block probes (chunk rule, token-count study); the Swift runner that loads, times and chains the stages and runs the whole generation natively. Build: `swiftc -O -parse-as-library wan_probe_run.swift -o ../results/wan_probe/wan_probe_run` |
| `convert_wan22_split.py` | `index` (tensor headers), `smallfiles` (tokenizer and configs), `parts` (non-block weights), `rope` (cos/sin tables), `meta` |
| `wan22_block0.py`, `wan22_block0_diag.py` | Block 0 with real weights against PyTorch; diagnosis of the block-0 error (branch isolation) |
| `wan22_block.py`, `wan22_parts.py`, `wan22_phase1b.py` | The final block stage (packed cross-attention text, norm guards); `wan22_phase1b.py chain` converts blocks 0-29 and builds the fp32 reference chain |
| `run_wan22_lowmem.py` | The 3-step sampler with the 30 block stages on the Neural Engine and the small parts in PyTorch; `--validate` compares step 1 with the reference |
| `wan22_taehv.py`, `wan22_coreml_parts.py` | taew2_2 in PyTorch; `TaeDecoder`, `TextProj`, `PatchEmbed`, `Head` stages and the constants (`mod_t*.bin`, `head_t*.bin`, `rope_*.bin`, `sampler.json`) |
| `encode_wan_prompts.py` | fp32 reference umT5 embeddings, streamed layer by layer |
| `run_wan22_coreml.py` | Embeddings or text -> frames in one native process on the Mac, with comparisons |
| `t5_prompts.py`, `t5_probes.py`, `t5_stage.py`, `t5_common.py` | Calibration prompts, Neural Engine micro-probes (overflow, GELU, RMS norm, attention), the layer graph |
| `t5_embed.py`, `t5_layer0.py`, `t5_layers.py`, `t5_final.py` | Embedding table, `T5Layer00..23` with their scaling knobs, `T5Final` |
| `t5_e2e.py` | End-to-end text-encoder checks |
| `wan22_iphone_check.py` | Compares outputs pulled from the phone with the Mac's and with the fp32 references |

On the phone, `tools/ane_probe/ANEProbe/WanMode.swift` runs the same runner code inside the probe app
(`ANEProbe --wan ...`); `tools/ane_probe/run_wan_on_device.sh`, `run_app_on_device.sh`, `phone_cp.sh` and
`wan22_iphone_runs.sh` drive it and the MobileDiffuser app over `devicectl`. They read the device id and
the two bundle ids from the environment or from `tools/ane_probe/device.env` (copy
[device.env.example](../tools/ane_probe/device.env.example)).

## What did not work, and lessons

- **Token count decides.** The smaller Wan2.1 1.3B model does not fit: its
  stride-8 VAE gives 32,760 tokens for the same clip (see above).
- **A stand-alone attention model** without weights was placed entirely on the CPU by Core ML, so
  "call a small attention model in a loop from the app" gave no Neural Engine data.
- **Identical padding rows** in cross-attention cost accuracy on the Neural Engine; packing them into one
  row with a log-count bias is exact and fixed it.
- **fp16 overflow** shows up in two places: LayerNorm / RMSNorm sums of squares in the denoiser, and the
  residual stream of umT5. The INT8 accumulator limit (about 2^21) overflows silently.
- **`JSONSerialization` drops a leading U+FEFF**; use `JSONDecoder` for `tokenizer.json`.
- **The pre-conversion estimate was optimistic**: 26-32 s per forward pass predicted, 33-37 s measured.

## Limitations

- One phone (iPhone 15 Pro), one clip format (81 frames, 832 x 480), text-to-video only (the image
  input of the TI2V model is not implemented).
- The tiny decoder is visibly weaker than the Wan2.2 VAE; decoder and denoiser artefacts are not
  separated.
- No dataset-scale quality evaluation; steps 2-3 have no fp32 reference.
- The fp16 overflow margins of the text encoder were calibrated on 34 prompts; an overflow would be
  silent.
- Prompts are cut at 255 tokens.
- About 20 minutes of first-run compilation, 10.9 GB of side-loaded files, foreground only.
- No energy measurement; thermal behaviour only over five consecutive clips.
- Seeded noise in Swift is not bit-identical to `torch.randn`.

## Licences

Wan2.2 TI2V-5B (Wan-AI), the FastWan2.2 weights (FastVideo) and umT5-XXL are Apache-2.0. taew2_2 and
TAEHV (madebyollin/taehv; weights `YiYiXu/taew2_2-diffusers`) are MIT. No weights or converted Core ML
files are included in this repository.
