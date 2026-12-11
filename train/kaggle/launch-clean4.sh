#!/usr/bin/env bash
# launch-clean4.sh [name] [steps]: a from-scratch model on the audited labels, to compare with session 3's fine-tune of
# clean-c8 (whose weights learned from the uncorrected labels). Both arms start from random weights (192:4:768, seed 8)
# with session 1's recipe (lr 8e-4, warmup 2000, cosine over 45,000 steps), one per T4:
#   chunk  the app's mask (chunk:8:8, aligned)
#   band   the low-latency band for `qv listen`
# Labels: ref-clean.json with the label-audit fixes (--relabel, private dataset qwesdme/qv-clean-fixes). Data: session 2's
# (fawazahmed0, zaib, every non-bench tlog shard incl. feats-tlog2), the same reciters excluded.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
NAME=${1:-qv-clean-train4}; STEPS=${2:-45000}
EXC="--exclude-reciters ayat-12-1-2020,ayyoub-ayat,muhanna-ayat,الحذيفي-ايات,Abdullah_Awad_al_Juhani__Murattal,Abdullaah --relabel @FIND:fixes.tsv@"
EXTRA=$(python3 -I -c 'import json,sys; e=sys.argv[1]; print(json.dumps({"CHECK":"1",
 "INIT_chunk":"192:4:768:8","X_chunk":"--lr 8e-4 --warmup 2000 --mask chunk:8:8 --up aligned "+e,
 "INIT_band":"192:4:768:8","X_band":"--lr 8e-4 --warmup 2000 "+e,
 "COPY_GB":"68","COPY_ORDER":"feats-zaib feats-c/tlog feats-tlog feats-tlog2 feats-qa","DECREASE":"chunk band","LOSS_MAX":"2.5","KEEP_EVERY":"5000","WATCH_S":"600","PLATEAU":"2.6","PLATEAU_STEP":"9000"}, ensure_ascii=False))' "$EXC")
"$HERE/push-train.sh" "$NAME" 690 39000 "chunk:0:$STEPS:2:0 band:1:$STEPS:2:0" "feats-qa=999,feats-c/tlog=999,feats-tlog=999,feats-tlog2=999,feats-zaib=999" "$EXTRA" \
  qv-clean-prep-a,qv-clean-prep-b,qv-clean-prep-t1,qv-clean-prep-t2,qv-clean-prep-u1,qv-clean-prep-u2,qv-clean-prep-u3 \
  qv-clean-zaib-feats,qv-clean-model,qv-clean-fixes
