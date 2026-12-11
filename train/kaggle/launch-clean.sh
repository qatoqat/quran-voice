#!/usr/bin/env bash
# The clean model's training session: both arms from random weights (192:4:768, seed 8; base.qvw gives only the mel
# normalization computed over the clean shards), one per T4, on the features of the clean prep kernels.
#   chunk  the mask the app runs (qv-engine CHUNK 8, LEFT 8: 320 ms chunks)
#   band   the low-latency band (lookahead R 0-2 frames, ~120 ms), the trainer's default mask
# lr 8e-4, warmup 2000, cosine over 45,000 steps (the from-random recipe that trained: round2.md "shuf"), average of
# the last 4 checkpoints (250 apart). kernel-train.py's watchdog stops an arm still above loss 2.6 at step 9000.
# Usage: kaggle/launch-clean.sh [name, default qv-clean-train] [steps, default 45000] [LIMIT] [prep kernels]
# 11 Dec: zaib's prep was still fetching, so the first session ran on qa + tlog:
#   LIMIT feats-qa=999,feats-c/tlog=99,feats-tlog=9, kernels qv-clean-prep-a,qv-clean-prep-b,qv-clean-prep-t1,qv-clean-prep-t2
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
NAME=${1:-qv-clean-train}; STEPS=${2:-45000}; LIMIT=${3:-}
KERNELS=${4:-qv-clean-prep-a,qv-clean-prep-b,qv-clean-prep-z,qv-clean-prep-t1,qv-clean-prep-t2}
EXTRA='{"CHECK":"1","INIT_chunk":"192:4:768:8","X_chunk":"--lr 8e-4 --warmup 2000 --mask chunk:8:8 --up aligned",'
EXTRA+='"INIT_band":"192:4:768:8","X_band":"--lr 8e-4 --warmup 2000","DECREASE":"chunk band","LOSS_MAX":"2.5",'
EXTRA+='"KEEP_EVERY":"5000","WATCH_S":"600","PLATEAU":"2.6","PLATEAU_STEP":"9000"}'
# cap 690 min (Kaggle stops a GPU session at 12 h); the arms get at most 39,000 s from the script's start.
"$HERE/push-train.sh" "$NAME" 690 39000 "chunk:0:$STEPS:2:0 band:1:$STEPS:2:0" "$LIMIT" "$EXTRA" "$KERNELS"
