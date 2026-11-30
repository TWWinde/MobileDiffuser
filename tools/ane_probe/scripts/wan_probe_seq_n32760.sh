#!/bin/bash
# Follow-up for 1.3B N=32760 after the 512-way split crashed Core ML (SIGBUS in Espresso TranslateSplit):
# standalone attention chunk in block-like [1,S,H*D] layout (the [1,H,S,D] version ran on CPU), then the
# full block with the query split done in two levels of <=256 pieces.
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python3}"   # a Python with torch, diffusers and coremltools
S="$HERE/wan_probe.py"
run() { echo "=== $(date +%T) $2"; "$PY" "$S" "$@" 2>&1 | grep "^\[job\]" | cut -c1-300; }
run chunkjob chunk_1.3B_N32760_qc64_flat --size 1.3B --n 32760 --qc 64 --layout flat --predict 10
run chunkjob chunk_1.3B_N32760_qc96_flat --size 1.3B --n 32760 --qc 96 --layout flat --predict 10
run job 1.3B_N32760_q512_split256 --size 1.3B --grid 21,30,52 --chunks 512 --split-max 256 --predict 3
