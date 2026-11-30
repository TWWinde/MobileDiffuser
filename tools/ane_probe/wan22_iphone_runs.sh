#!/usr/bin/env bash
# The iPhone runs of the Wan2.2 TI2V-5B pipeline (FastWan 3-step, 81 frames 832x480, everything on the ANE).
# Files must already be on the phone (wan22_iphone_runs.sh stage, then phone_cp.sh to ...; 10.9 GB, about 5 min by USB).
#   wan22_iphone_runs.sh stage         assemble results/wan22_iphone/stage/{wan,in,cases} for copying to the phone
#   wan22_iphone_runs.sh t5            encoder for p0 (first run compiles the 24 layers on the phone), p1, fox, egret
#                                      with per-layer dumps, then three warm timing runs of p0 (two plain, one prefetch)
#   wan22_iphone_runs.sh gen TAG NAME [extra runner flags]
#                                      text -> frames for in/t5_TAG, outputs in out/NAME (x0 of every step dumped)
#   wan22_iphone_runs.sh plans [MODEL ...]
#                                      MLComputePlan placement on the phone, one model of each kind by default
# Logs: results/wan22_iphone/logs/<run>.log; pull results with scripts/wan22_iphone_check.py pull out/<run>.
set -uo pipefail
cd "$(dirname "$0")"
R=./run_wan_on_device.sh
export TAIL="${TAIL:-8}"
case "$1" in
  stage)
    # APFS clones (no extra disk space while the originals exist) of exactly what the runner reads on the phone
    S=../../coreml_wan22_5b_480x832_81f
    ST=results/wan22_iphone/stage
    mkdir -p "$ST/wan" "$ST/in" "$ST/cases"
    for f in "$S"/Block??.mlmodelc "$S"/T5Layer??.mlmodelc "$S"/T5Final.mlmodelc "$S"/TextProj.mlmodelc \
             "$S"/PatchEmbed.mlmodelc "$S"/Head.mlmodelc "$S"/TaeDecoder.mlmodelc; do
      [ -e "$ST/wan/$(basename "$f")" ] || cp -c -R "$f" "$ST/wan/"
    done
    for f in t5_encoder.json t5_embed.json t5_embed.int8 t5_embed_rowscale.f32 t5_embed_fallback_ids.i32 \
             t5_embed_fallback_rows.f16 sampler.json rope_cos.bin rope_sin.bin mod_t1000.bin mod_t757.bin mod_t522.bin \
             head_t1000.bin head_t757.bin head_t522.bin; do
      [ -e "$ST/wan/$f" ] || cp -c "$S/$f" "$ST/wan/"
    done
    [ -d "$ST/in/block0" ] || cp -c -R results/wan22_mac/phase1b/block0/inputs "$ST/in/block0"
    printf 'in/block0 out/block0\n' > "$ST/cases/block0.txt"
    for t in p0 p1 fox egret; do
      [ -d "$ST/in/t5_$t" ] || cp -c -R "results/wan22_mac/phase4/gen/work/inputs_t5_$t" "$ST/in/t5_$t"
    done
    echo "staged in $ST (wan: $(find "$ST/wan" -type f | wc -l | tr -d ' ') files). Copy to the phone with:"
    echo "  ./phone_cp.sh to $ST/wan wan && ./phone_cp.sh to $ST/in in && ./phone_cp.sh to $ST/cases cases"
    ;;
  t5)
    $R t5_p0 2400 -- --t5 wan --token-ids in/t5_p0/ids.i32 --out out/t5_p0 --dump-dir out/t5_p0/dump
    for t in p1 fox egret; do
      $R t5_$t 900 -- --t5 wan --token-ids in/t5_$t/ids.i32 --out out/t5_$t --dump-dir out/t5_$t/dump
    done
    $R t5w_p0 900 -- --t5 wan --token-ids in/t5_p0/ids.i32 --out out/t5w_p0
    $R t5w2_p0 900 -- --t5 wan --token-ids in/t5_p0/ids.i32 --out out/t5w2_p0
    $R t5wp_p0 900 -- --t5 wan --token-ids in/t5_p0/ids.i32 --out out/t5wp_p0 --prefetch
    ;;
  gen)
    TAG="$2"; NAME="$3"; shift 3
    $R "$NAME" "${LIMIT:-3000}" -- --generate wan --inputs "in/t5_$TAG" --out "out/$NAME" --token-ids "in/t5_$TAG/ids.i32" \
       --steps 3 --dump-latents "$@"
    ;;
  plans)
    shift
    for m in "${@:-T5Layer00 T5Layer19 T5Final TextProj PatchEmbed Head TaeDecoder Block15 Block29}"; do
      for mm in $m; do $R "plan_$mm" 900 -- --plan "wan/$mm.mlmodelc"; done
    done
    ;;
  *) echo "usage: wan22_iphone_runs.sh stage | t5 | gen TAG NAME [flags] | plans [MODEL ...]"; exit 2 ;;
esac
