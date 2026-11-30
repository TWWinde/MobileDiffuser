#!/bin/bash
# Query-chunk size sweep (requested after the first pass), run after wan_probe_seq.sh 1.3B and chunk.
# Same watchdog rules; each item continues even if the previous one was killed, except that a kill
# is recorded in results.jsonl. Usage: wan_probe_seq_sweep.sh [1|all]
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python3}"   # a Python with torch, diffusers and coremltools
S="$HERE/wan_probe.py"
run() { echo "=== $(date +%T) $2"; "$PY" "$S" "$@" 2>&1 | grep "^\[job\]" | cut -c1-300; }
run job 5B_N8190_q96 --size 5B --grid 21,15,26 --chunks 96
run job 5B_N8190_q128 --size 5B --grid 21,15,26 --chunks 128
[ "$1" = "1" ] && exit 0
run job 5B_N12090_q160 --size 5B --grid 31,15,26 --chunks 160
run job 5B_N12090_q192 --size 5B --grid 31,15,26 --chunks 192
run job 5B_N8190_q64_ffsplit_retry --size 5B --grid 21,15,26 --chunks 64 --variant ffsplit
