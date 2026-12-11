#!/usr/bin/env bash
# Stage a run on Kaggle: private dataset (source, ref.json, v5 weights, run scripts) + GPU script kernel.
# Usage: scripts/kaggle/push.sh [kaggle-username] [b|c]   (default c; token in ~/.kaggle)
#   b: from-scratch 24 M model on everyayah (run.sh); c: v5 fine-tuned for ordinary voices (run-c.sh)
# Then:  data/kaggle/.venv/bin/kaggle kernels status <user>/quran-voice-run-c
#        data/kaggle/.venv/bin/kaggle kernels output <user>/quran-voice-run-c -p runs/kaggle-c
set -euo pipefail
cd "$(dirname "$0")/../.."
K="data/kaggle/.venv/bin/python3 scripts/kaggle/kaggle4.py"
U=${1:-$($K config view 2>/dev/null | sed -n "s/^- username: //p")}
RUN=${2:-c}
SCRIPT=$([ "$RUN" = b ] && echo run.sh || echo run-$RUN.sh)
[ -n "$U" ] || { echo "no kaggle username (token missing?)"; exit 1; }
D=data/kaggle/dataset; N=data/kaggle/kernel
rm -rf $D $N && mkdir -p $D $N
tar --exclude=./data --exclude=./runs --exclude=./target --exclude=./.git --exclude=./extension/engine --exclude=./web/node_modules -czf $D/quran-voice-src.tar.gz .
cp data/ref.json scripts/kaggle/run.sh scripts/kaggle/run-c.sh $D/
mkdir -p $D/v5 && cp runs/v5/model.bpk runs/v5/config.json runs/v5/norm.json $D/v5/
cat > $D/dataset-metadata.json <<JSON
{ "title": "quran-voice-src", "id": "$U/quran-voice-src", "licenses": [{ "name": "other" }] }
JSON
if $K datasets status "$U/quran-voice-src" >/dev/null 2>&1; then
  $K datasets version -p $D -m "update $(date -Iseconds)"
else
  $K datasets create -p $D        # private by default
fi
sed "s/run\.sh/$SCRIPT/; s/run B/run ${RUN^^}/" scripts/kaggle/kernel.py > $N/kernel.py
cat > $N/kernel-metadata.json <<JSON
{ "id": "$U/quran-voice-run-$RUN", "title": "quran-voice-run-$RUN", "code_file": "kernel.py",
  "language": "python", "kernel_type": "script", "is_private": true,
  "enable_gpu": true, "enable_internet": true,
  "dataset_sources": ["$U/quran-voice-src"], "competition_sources": [], "kernel_sources": [] }
JSON
sleep 20   # let the dataset finish processing before the kernel mounts it
$K kernels push -p $N
