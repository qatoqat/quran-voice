#!/usr/bin/env bash
# launch-clean3.sh [name] [steps]: the third clean session, a short fine-tune of clean-c8 (private dataset
# qwesdme/qv-clean-model) at the app's chunk mask, two arms on the two T4s:
#   sw    --switch 0.12,1.0,1.5: 12% of items join reader A's ayah k, a pause, and reader B's ayah k+1 (reader changes
#         mid-recitation; earlier lineages cut wrong jumps on phone and long pro recordings with it)
#   ctrl  the same without --switch, to tell the switch's effect from the extra steps
# lr 1e-4 (clean-c8's own), fewer steps than session 2 (whose 40,000 steps at 3e-4 lowered PER but tracked worse).
# Both arms train on the label-audit fixes (--relabel, private dataset qwesdme/qv-clean-fixes; train/eval/label_classify.py).
# Data: fawazahmed0 (feats-qa), zaib and the first session's tlog (feats-c/tlog, feats-tlog); feats-tlog2 is left out.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
NAME=${1:-qv-clean-train3}; STEPS=${2:-12000}
EXC="--exclude-reciters ayat-12-1-2020,ayyoub-ayat,muhanna-ayat,الحذيفي-ايات,Abdullah_Awad_al_Juhani__Murattal,Abdullaah"
EXTRA=$(python3 -I -c 'import json,sys; e=sys.argv[1]; base="--lr 1e-4 --warmup 300 --mask chunk:8:8 --up aligned --init @FIND:clean-c8/weights.qvw@ --relabel @FIND:fixes.tsv@ "+e
print(json.dumps({"CHECK":"1", "X_sw": base+" --switch 0.12,1.0,1.5", "X_ctrl": base,
 "COPY_GB":"68","COPY_ORDER":"feats-zaib feats-c/tlog feats-tlog feats-qa","DECREASE":"sw ctrl","LOSS_MAX":"2.0","KEEP_EVERY":"2000","WATCH_S":"600","PLATEAU":"2.6","PLATEAU_STEP":"9000"}, ensure_ascii=False))' "$EXC")
"$HERE/push-train.sh" "$NAME" 690 39000 "sw:0:$STEPS:2:0 ctrl:1:$STEPS:2:0" "feats-qa=999,feats-c/tlog=999,feats-tlog=999,feats-zaib=999" "$EXTRA" \
  qv-clean-prep-a,qv-clean-prep-b,qv-clean-prep-t1,qv-clean-prep-t2 \
  qv-clean-zaib-feats,qv-clean-model,qv-clean-fixes
