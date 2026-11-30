# Sourced by the device wrappers in this folder (run_wan_on_device.sh, run_app_on_device.sh, phone_cp.sh,
# run_on_device.sh). Defines:
#   DEVICE           identifier of the iPhone (xcrun devicectl list devices)                       required
#   ANEPROBE_BUNDLE  bundle id tools/ane_probe/ANEProbe was signed with      default com.example.ANEProbe
#   APP_BUNDLE       bundle id the MobileDiffuser app was signed with        default com.example.MobileDiffuser
# Values come from the environment or, where the environment does not set them, from device.env next to
# this file (not tracked; copy device.env.example).
_ane_probe_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$_ane_probe_dir/device.env" ]; then
  while IFS='=' read -r _k _v; do
    case "$_k" in ''|\#*) continue ;; esac
    _v="${_v%%#*}"                              # drop a trailing comment
    _v="${_v%"${_v##*[![:space:]]}"}"           # and trailing spaces
    if [ -z "${!_k-}" ]; then export "$_k=$_v"; fi
  done < "$_ane_probe_dir/device.env"
fi
: "${DEVICE:?set DEVICE to the identifier of your iPhone (xcrun devicectl list devices), in the environment or in tools/ane_probe/device.env}"
ANEPROBE_BUNDLE="${ANEPROBE_BUNDLE:-com.example.ANEProbe}"
APP_BUNDLE="${APP_BUNDLE:-com.example.MobileDiffuser}"
