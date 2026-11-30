#!/bin/bash
# Usage: run_sd35_variant.sh <name> <convert_block_sd35.py args...>
# Converts one SD3.5M block variant, compiles it, prints MLComputePlan placement, times ANE + CPU
# predictions on identical inputs and compares numerics. Everything goes under sd35m_probe/.
set -u
NAME=$1; shift
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
P=$ROOT/sd35m_probe
PY="${PY:-python3}"   # a Python with torch, diffusers 0.34 and coremltools
NRUNS=${NRUNS:-15}
avail_gb() { df -g ~ | awk 'NR==2{print $4}'; }
echo "=== $NAME  args: $*  $(date)"
echo "[disk] free before: $(avail_gb) GB"
if [ "$(avail_gb)" -lt 8 ]; then echo "STOP: free disk < 8 GB"; exit 2; fi
IO=$P/io/$NAME; mkdir -p "$IO" "$P/models"
PKG=$P/models/$NAME.mlpackage
t0=$(date +%s)
$PY "$ROOT/scripts/convert_block_sd35.py" "$@" --io-dir "$IO" --out "$PKG" 2>&1 | grep -vE "Warning|warn\(|^\s*$|Running|Converting PyTorch|it/s\]|passes/s\]|ops/s\]" || true
echo "[time] convert script wall $(( $(date +%s) - t0 ))s"
[ -d "$PKG" ] || { echo "convert failed"; exit 1; }
echo "[size] mlpackage $(du -sh "$PKG" | cut -f1)"
t0=$(python3 -c 'import time;print(time.time())')
xcrun coremlcompiler compile "$PKG" "$P/models" >/dev/null
echo "[time] coremlcompiler $(python3 -c "import time;print(f'{time.time()-$t0:.1f}')")s"
MC=$P/models/$NAME.mlmodelc
echo "[size] mlmodelc $(du -sh "$MC" | cut -f1)"
echo "[disk] free after convert: $(avail_gb) GB"
"$P/bin/placement" "$MC"
UNITS=ane "$P/bin/run_io_probe" "$MC" "$IO" ane "$NRUNS"
UNITS=cpu "$P/bin/run_io_probe" "$MC" "$IO" cpu "${NRUNS_CPU:-5}"
$PY "$ROOT/scripts/compare_io_sd35.py" "$IO"
echo "[disk] free end: $(avail_gb) GB"
