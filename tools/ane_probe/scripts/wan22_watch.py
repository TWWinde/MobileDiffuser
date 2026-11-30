#!/usr/bin/env python3
"""Run one command as its own process under wan_probe.watched (kill when vm_stat available memory < 4 GB,
child-tree RSS > 12 GB, or wall time > --limit seconds). HF token variables are removed from the child env.

Usage: wan22_watch.py --limit 1800 --log LOGFILE -- CMD [ARGS...]
Prints and appends to the log one line: [watchdog] status wall peaks; exit code 0 only if status == ok.
"""
import argparse, json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
    os.environ.pop(k, None)
from wan_probe import watched  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=float, required=True)
ap.add_argument("--log", required=True)
ap.add_argument("cmd", nargs=argparse.REMAINDER)
a = ap.parse_args()
cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
Path(a.log).parent.mkdir(parents=True, exist_ok=True)
st, wall, pk = watched(cmd, a.log, a.limit)
print(json.dumps(dict(status=st, wall_s=round(wall, 1), **pk)))
sys.exit(0 if st == "ok" else 1)
