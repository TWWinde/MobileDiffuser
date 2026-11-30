#!/usr/bin/env bash
# Copy files between this Mac and an app's data container on the connected iPhone (default: Documents of ANEProbe).
#   phone_cp.sh to   LOCAL_PATH  REMOTE_PATH_BELOW_ROOT     (unchanged files are skipped by devicectl)
#   phone_cp.sh from REMOTE_PATH_BELOW_ROOT  LOCAL_PATH     (single files only)
#   phone_cp.sh ls   [SUBDIR_BELOW_ROOT]
# The MobileDiffuser app instead of ANEProbe:
#   BUNDLE=app ROOT="Library/Application Support/MobileDiffuserModels" phone_cp.sh ...
# (BUNDLE may also be any bundle id.) Device and bundle ids: device_env.sh (environment or device.env).
set -uo pipefail
. "$(dirname "$0")/device_env.sh"
case "${BUNDLE:-probe}" in
  probe) BUNDLE="$ANEPROBE_BUNDLE" ;;
  app)   BUNDLE="$APP_BUNDLE" ;;
esac
ROOT="${ROOT:-Documents}"
DOM=(--device "$DEVICE" --domain-type appDataContainer --domain-identifier "$BUNDLE")
case "${1:-}" in
  to)   xcrun devicectl device copy to   "${DOM[@]}" --source "$2" --destination "$ROOT/$3" ;;
  from) xcrun devicectl device copy from "${DOM[@]}" --source "$ROOT/$2" --destination "$3" ;;
  ls)   xcrun devicectl device info files "${DOM[@]}" --subdirectory "$ROOT${2:+/$2}" ;;
  *)    echo "usage: phone_cp.sh to|from|ls ..."; exit 2 ;;
esac
