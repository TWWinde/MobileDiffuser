#!/usr/bin/env bash
# Launch the MobileDiffuser app on the connected iPhone with launch arguments and the console attached, e.g. the
# headless Wan2.2 check:
#   run_app_on_device.sh NAME [LIMIT_S] -- --wan-autorun --wan-prompt "..." --wan-seed 42 --wan-dump --wan-exit
# Console output goes to results/wan22_iphone/logs/NAME.log. The app must exit by itself (--wan-exit); after LIMIT_S
# seconds (default 3600) the console is dropped. Afterwards ANEProbe is started in --idle mode so the screen stays
# on for the next launch (end the session with: IDLE=1 run_wan_on_device.sh bye 30 -- --idle 1). That relaunch
# brings ANEProbe to the foreground: stop this script first if somebody is using the phone.
# Device and bundle ids: device_env.sh (environment or device.env).
# Files of the app: BUNDLE=app ROOT=Documents ./phone_cp.sh to|from|ls ...
set -uo pipefail
cd "$(dirname "$0")"
. ./device_env.sh
APP="$APP_BUNDLE"
NAME="$1"; shift
LIMIT=3600
if [ "$1" != "--" ]; then LIMIT="$1"; shift; fi
shift
LOG="results/wan22_iphone/logs/$NAME.log"
mkdir -p results/wan22_iphone/logs
echo "=== $(date '+%F %T') $*" > "$LOG"
xcrun devicectl device process launch --device "$DEVICE" --terminate-existing --console "$APP" "$@" >> "$LOG" 2>&1 &
PID=$!
T0=$(date +%s)
while kill -0 "$PID" 2>/dev/null; do
  sleep 2
  if [ $(( $(date +%s) - T0 )) -gt "$LIMIT" ]; then
    echo "=== LIMIT ${LIMIT}s exceeded, dropping the console" >> "$LOG"
    kill "$PID" 2>/dev/null
    break
  fi
done
wait "$PID" 2>/dev/null
RC=$?
echo "=== devicectl exit=$RC after $(( $(date +%s) - T0 ))s" >> "$LOG"
xcrun devicectl device process launch --device "$DEVICE" --terminate-existing "$ANEPROBE_BUNDLE" --wan --idle "${IDLE:-900}" > /dev/null 2>&1
grep -E "\[Wan\]|rror|terminated|exit=|LIMIT" "$LOG" | tail -n "${TAIL:-80}"
exit "$RC"
