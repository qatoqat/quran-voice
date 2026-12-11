#!/usr/bin/env bash
# launch-clean2.sh [name] [steps]: the second clean session. Both arms continue from the first session's averaged weights
# (private dataset qwesdme/qv-clean-model), on every clean-shards.txt folder: fawazahmed0, all 73 non-bench tlog shards
# (feats-c/tlog, feats-tlog, feats-tlog2), the first session's 87 fawazahmed0 files (feats-qa; the other 174, feats-qa2, would not fit the ~85-90 GB local disk) and zaib (qwesdme/qv-clean-zaib-feats). Abdullah Awad al-Juhani's zaib clips
# are excluded: the first model scored 100% PER on every sampled one (audio and file names disagree).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
NAME=${1:-qv-clean-train2}; STEPS=${2:-40000}
EXC="--exclude-reciters ayat-12-1-2020,ayyoub-ayat,muhanna-ayat,الحذيفي-ايات,Abdullah_Awad_al_Juhani__Murattal"
EXTRA=$(python3 -I -c 'import json,sys; e=sys.argv[1]; print(json.dumps({"CHECK":"1",
 "X_chunk":"--lr 3e-4 --warmup 500 --mask chunk:8:8 --up aligned --init @FIND:clean-c8/weights.qvw@ "+e,
 "X_band":"--lr 3e-4 --warmup 500 --init @FIND:clean-band/model.qvw@ "+e,
 "COPY_GB":"68","COPY_ORDER":"feats-zaib feats-c/tlog feats-tlog feats-tlog2 feats-qa","DECREASE":"chunk band","LOSS_MAX":"2.0","KEEP_EVERY":"5000","WATCH_S":"600","PLATEAU":"2.6","PLATEAU_STEP":"9000"}, ensure_ascii=False))' "$EXC")
"$HERE/push-train.sh" "$NAME" 690 39000 "chunk:0:$STEPS:2:0 band:1:$STEPS:2:0" "feats-qa=999,feats-c/tlog=999,feats-tlog=999,feats-tlog2=999,feats-zaib=999" "$EXTRA" \
  qv-clean-prep-a,qv-clean-prep-b,qv-clean-prep-t1,qv-clean-prep-t2,qv-clean-prep-u1,qv-clean-prep-u2,qv-clean-prep-u3 \
  qv-clean-zaib-feats,qv-clean-model
