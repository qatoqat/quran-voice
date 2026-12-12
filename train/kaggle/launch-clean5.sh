#!/usr/bin/env bash
# launch-clean5.sh [name] [steps]: the fifth clean session, a fine-tune of clean-r3 (private dataset qwesdme/qv-clean-model)
# on the second label audit (private dataset qwesdme/qv-clean-fixes2): tlog labels changed only where clean-c8 and clean-r3
# agree, the clip dropped where they disagree (train/eval/labelbench/agree.py); other sources keep clean-c8's verdicts.
# Run 4 (from scratch on the first audit) tracked worse than clean-r3 (a fine-tune), so this fine-tunes again.
# Arms on the two T4s, both at the app's chunk mask, lr 1e-4 as run 3:
#   sw    --switch 0.12,1.0,1.5 (run 3's)
#   sw25  --switch 0.25,1.0,1.5: twice the reader changes mid-recitation (wrong jumps are the gap left)
# Data: every non-bench source, feats-tlog2 included now that its labels are audited twice.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
NAME=${1:-qv-clean-train5}; STEPS=${2:-12000}
EXC="--exclude-reciters ayat-12-1-2020,ayyoub-ayat,muhanna-ayat,الحذيفي-ايات,Abdullah_Awad_al_Juhani__Murattal,Abdullaah"
EXTRA=$(python3 -I -c 'import json,sys; e=sys.argv[1]; base="--lr 1e-4 --warmup 300 --mask chunk:8:8 --up aligned --init @FIND:clean-r3/weights.qvw@ --relabel @FIND:fixes2.tsv@ "+e
print(json.dumps({"CHECK":"1", "X_sw": base+" --switch 0.12,1.0,1.5", "X_sw25": base+" --switch 0.25,1.0,1.5",
 "COPY_GB":"68","COPY_ORDER":"feats-zaib feats-c/tlog feats-tlog feats-tlog2 feats-qa","DECREASE":"sw sw25","LOSS_MAX":"2.0","KEEP_EVERY":"2000","WATCH_S":"600","PLATEAU":"2.6","PLATEAU_STEP":"9000"}, ensure_ascii=False))' "$EXC")
"$HERE/push-train.sh" "$NAME" 690 39000 "sw:0:$STEPS:2:0 sw25:1:$STEPS:2:0" "feats-qa=999,feats-c/tlog=999,feats-tlog=999,feats-tlog2=999,feats-zaib=999" "$EXTRA" \
  qv-clean-prep-a,qv-clean-prep-b,qv-clean-prep-t1,qv-clean-prep-t2,qv-clean-prep-u1,qv-clean-prep-u2,qv-clean-prep-u3 \
  qv-clean-zaib-feats,qv-clean-model,qv-clean-fixes2
