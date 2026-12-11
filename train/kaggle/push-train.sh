#!/usr/bin/env bash
# push-train.sh <name> <cap min> <deadline s> <arms> <limit> <extra json> <kernel sources, comma separated> [<more private datasets, comma separated>]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); D=$(mktemp -d)
python3 -I - "$HERE/kernel-train.py" "$D" "$@" <<'PY'
import json, sys
src, d, name, cap, deadline, arms, limit, extra, kernels = sys.argv[1:10]
datasets = ["qwesdme/qv-clean-src"] + ["qwesdme/" + x for x in (sys.argv[10] if len(sys.argv) > 10 else "").split(",") if x]
json.loads(extra)
t = open(src).read()
for k, v in {"CAP": cap, "DEADLINE": deadline, "ARMS": arms, "LIMIT": limit, "EXTRA": extra}.items():
    t = t.replace(f"@{k}@", v)
open(f"{d}/kernel.py", "w").write(t)
json.dump({"id": f"qwesdme/{name}", "title": name, "code_file": "kernel.py", "language": "python", "kernel_type": "script", "is_private": True,
           "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": datasets,
           "competition_sources": [], "kernel_sources": ["qwesdme/" + k for k in kernels.split(",")]}, open(f"{d}/kernel-metadata.json", "w"))
PY
timeout 280 kaggle kernels push -p "$D" | tail -1; rm -rf "$D"   # the installed Kaggle CLI (pip install kaggle; KAGGLE_API_TOKEN)
