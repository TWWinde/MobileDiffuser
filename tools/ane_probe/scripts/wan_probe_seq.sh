#!/bin/bash
# Sequential driver for wan_probe.py jobs: one family per call, stops the family after the first
# kill/failure. Usage: wan_probe_seq.sh 5B|1.3B
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python3}"   # a Python with torch, diffusers and coremltools
S="$HERE/wan_probe.py"
R="$HERE/../results/wan_probe/results.jsonl"
run() {  # name args...
  echo "=== $(date +%T) $2"
  "$PY" "$S" "$@" 2>&1 | grep "^\[job\]" | cut -c1-300
  if tail -1 "$R" | grep -qE '"(convert_status|run_status)": "(killed|failed|skipped)'; then
    echo "=== stop family after $2"; exit 1
  fi
}
case "$1" in
5B)
  run job 5B_N8190_q32 --size 5B --grid 21,15,26 --chunks 32
  run job 5B_N8190_q64 --size 5B --grid 21,15,26 --chunks 64
  run job 5B_N8190_noattn --size 5B --grid 21,15,26 --chunks 32 --variant noattn
  run job 5B_N8190_q32_ffsplit --size 5B --grid 21,15,26 --chunks 32 --variant ffsplit
  run job 5B_N12090_q96 --size 5B --grid 31,15,26 --chunks 96 --predict 5
  ;;
1.3B)
  # chunk counts chosen for ~50 MB score tensors (5B results: 77-100 MB chunks were markedly slower)
  run job 1.3B_N7800_q30 --size 1.3B --grid 5,30,52 --chunks 30
  run job 1.3B_N14040_q95 --size 1.3B --grid 9,30,52 --chunks 95
  run job 1.3B_N14040_noattn --size 1.3B --grid 9,30,52 --chunks 95 --variant noattn
  run job 1.3B_N23296_q259 --size 1.3B --grid 16,28,52 --chunks 259 --predict 5
  run job 1.3B_N32760_q512 --size 1.3B --grid 21,30,52 --chunks 512 --predict 3
  ;;
5Bextra)
  run job 5B_N8190_q64_ffsplit --size 5B --grid 21,15,26 --chunks 64 --variant ffsplit
  run job 5B_N8190_q128 --size 5B --grid 21,15,26 --chunks 128
  run job 5B_N12090_q144 --size 5B --grid 31,15,26 --chunks 144
  ;;
chunk)
  run chunkjob chunk_1.3B_N32760_qc64 --size 1.3B --n 32760 --qc 64 --predict 10
  run chunkjob chunk_1.3B_N32760_qc96 --size 1.3B --n 32760 --qc 96 --predict 10
  ;;
esac
