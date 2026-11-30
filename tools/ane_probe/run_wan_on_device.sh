#!/usr/bin/env bash
# Run one wan_probe_run command inside ANEProbe on the connected iPhone (see ANEProbe/WanMode.swift).
#   run_wan_on_device.sh NAME [LIMIT_S] -- <wan arguments; paths relative to the app's Documents folder>
# Console output goes to results/wan22_iphone/logs/NAME.log. When the command has exited (or LIMIT_S seconds have
# passed, default 1800) the app is relaunched in --idle mode without a console, so the screen stays on and the next
# launch does not find a locked phone; that relaunch also terminates an instance that is stuck.
# Device and bundle ids: device_env.sh (environment or device.env). Copy files with phone_cp.sh.
set -uo pipefail
cd "$(dirname "$0")"
. ./device_env.sh
BUNDLE="$ANEPROBE_BUNDLE"
NAME="$1"; shift
LIMIT=1800
if [ "$1" != "--" ]; then LIMIT="$1"; shift; fi
shift
LOG="results/wan22_iphone/logs/$NAME.log"
mkdir -p results/wan22_iphone/logs
echo "=== $(date '+%F %T') $*" > "$LOG"
xcrun devicectl device process launch --device "$DEVICE" --terminate-existing --console "$BUNDLE" --wan "$@" >> "$LOG" 2>&1 &
PID=$!
T0=$(date +%s)
while kill -0 "$PID" 2>/dev/null; do
  sleep 2
  if [ $(( $(date +%s) - T0 )) -gt "$LIMIT" ]; then
    echo "=== LIMIT ${LIMIT}s exceeded, stopping" >> "$LOG"
    kill "$PID" 2>/dev/null
    break
  fi
done
wait "$PID" 2>/dev/null
RC=$?
echo "=== devicectl exit=$RC after $(( $(date +%s) - T0 ))s" >> "$LOG"
xcrun devicectl device process launch --device "$DEVICE" --terminate-existing "$BUNDLE" --wan --idle "${IDLE:-900}" > /dev/null 2>&1
grep -v "\[WAN\] hb " "$LOG" | tail -n "${TAIL:-80}"
exit "$RC"
