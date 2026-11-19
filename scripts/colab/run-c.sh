#!/usr/bin/env bash
# Run C on a Colab GPU: v5 fine-tuned for ordinary voices and reading speeds. Professional recitation
# plus Tarteel phone recordings (deepdml/tlog-clean-sf16k, fetched here; shard 00068 is never trained
# on: it is tlog-dev), room/mic augmentation with noise down to 0 dB SNR and some mumbling (500 Hz
# low-pass), level matching, tempo 0.7-1.4 for slow (tarteel) and fast (hadr) readers, and a looser
# filter (v5 loss <= 4.5 per unit, 0.10-0.35 s per unit): v6 kept only clips v5 already heard (<= 2.5,
# half of them) and did not move the amateur bench (Fable, 20 Nov).
# The reference text comes from the public quran.com API; the source and v5 come from Drive
# (scripts/colab/bundle.sh makes the folder to upload as MyDrive/quran-voice/upload).
#
#   !bash /content/drive/MyDrive/quran-voice/upload/run-c.sh          starts it in the background (UP=<dir> if the files are elsewhere)
#   !bash /content/drive/MyDrive/quran-voice/upload/run-c.sh status   stage, last log lines, GPU
#
# Everything is logged to MyDrive/quran-voice/runs/c2, where the checkpoints go too, so a disconnect
# loses little: running it again resumes from the last checkpoint.
set -euo pipefail
UP=${UP:-/content/drive/MyDrive/quran-voice/upload}
OUT=/content/drive/MyDrive/quran-voice/runs/c2
SRC=/content/qv; TMP=/content/tmp; QV=$SRC/target/release/qv
mkdir -p $TMP/feats-pro $TMP/feats-tlog $TMP/feats-dev $OUT
stage() { echo "$(date +%H:%M:%S) $*" | tee -a $OUT/stage.txt; }

case "${1:-start}" in
status)
  set +e  # a missing log (still building) must not end the report early
  tail -n 3 $OUT/stage.txt 2>/dev/null; tail -n 4 $OUT/log.txt 2>/dev/null
  grep "eval step" $OUT/log.txt 2>/dev/null | tail -n 3
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null || echo "no GPU"
  [ -f $TMP/pid ] && kill -0 "$(cat $TMP/pid)" 2>/dev/null && echo "running (pid $(cat $TMP/pid))" || echo "not running"
  exit 0 ;;
start)
  if [ -f $TMP/pid ] && kill -0 "$(cat $TMP/pid)" 2>/dev/null; then echo "already running (pid $(cat $TMP/pid))"; exit 0; fi
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "no GPU: Runtime > Change runtime type > T4 GPU"; exit 1; }
  nohup bash "$0" work >> $OUT/stdout.txt 2>&1 &
  echo $! > $TMP/pid; echo "started (pid $!); progress: bash $0 status"; exit 0 ;;
work) ;;
*) echo "usage: $0 [start|status]"; exit 1 ;;
esac

stage "setup"
export CARGO_HOME=$TMP/cargo RUSTUP_HOME=$TMP/rustup PATH=$TMP/cargo/bin:$PATH
[ -x $TMP/cargo/bin/cargo ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null
if [ ! -x $QV ]; then
  rm -rf $SRC && mkdir -p $SRC && tar -xzf $UP/quran-voice-src.tar.gz -C $SRC
  stage "build (CUDA)"
  (cd $SRC && cargo build --release -p qv --no-default-features --features cuda 2>&1 | tail -n 3)
fi
cd $SRC
mkdir -p data $TMP/v5 && cp $UP/v5/* $TMP/v5/
[ -s data/ref.json ] || { stage "reference from the quran.com API"; $QV ref --from-api | tail -n 1; }

# A shard at a time: fetch, prep into features, delete (the disk holds features, not audio).
hf() { curl -sfL --retry 4 -o "$2" "https://huggingface.co/datasets/$1"; }
pro() { p=$(sed -n "$(( $1 + 1 ))p" $TMP/pro.txt); f=$TMP/$(basename $p)
  [ -s $TMP/feats-pro/$(basename $p .parquet).json ] && return
  hf "tarteel-ai/everyayah/resolve/main/$p" $f && $QV prep --out-dir $TMP/feats-pro $f >/dev/null; rm -f $f; }
tlog() { n=$(printf %05d $1); f=$TMP/clean-$n.parquet
  [ -s $2/clean-$n.json ] && return
  hf "deepdml/tlog-clean-sf16k/resolve/main/data/clean-$n.parquet" $f && $QV prep --out-dir $2 --text-col label --reciter-col path $f >/dev/null; rm -f $f; }
export -f hf pro tlog; export TMP QV
if [ ! -s $TMP/data-done ]; then
  stage "data"
  curl -s "https://huggingface.co/api/datasets/tarteel-ai/everyayah/tree/main/data" | python3 -c "
import json,sys; [print(x['path']) for x in json.load(sys.stdin) if '/train-' in x['path']]" > $TMP/pro.txt
  PRO=${PRO_SHARDS:-16}; TLOG=${TLOG_SHARDS:-28}
  seq 0 $(( $(wc -l < $TMP/pro.txt) / PRO )) $(( $(wc -l < $TMP/pro.txt) - 1 )) | head -$PRO | xargs -P 4 -I{} bash -c 'pro {}'
  python3 -c "
n=$TLOG; print(' '.join(map(str, sorted({round(i*79/n) for i in range(n)} - {68}))))" | tr ' ' '\n' | xargs -P 4 -I{} bash -c 'tlog {} $TMP/feats-tlog'
  tlog 68 $TMP/feats-dev
  sed -i 's/"reciter":"tlog"/"reciter":"tlogdev"/g' $TMP/feats-dev/*.json
  stage "features: $(du -sh $TMP/feats-pro | cut -f1) pro, $(du -sh $TMP/feats-tlog | cut -f1) tlog, $(du -sh $TMP/feats-dev | cut -f1) dev"
  touch $TMP/data-done
fi

if [ ! -s $TMP/tlog-strict.tsv ]; then
  stage "scoring tlog with v5 (strict filter)"
  $QV train --device cuda --run $TMP/v5 --feats $TMP/feats-tlog --valid-reciters none --init $TMP/v5/model.bpk \
    --level-match --score-out $TMP/tlog.tsv >/dev/null
  python3 - $TMP/tlog.tsv > $TMP/tlog-strict.tsv <<'PY'
import sys
for l in open(sys.argv[1]):
    f = l.rstrip("\n").split("\t")
    try:
        rate = int(f[5]) * 0.01 / max(int(f[6]), 1)  # feature frames are 10 ms
        if not 0.10 <= rate <= 0.35: f[7] = "99"
    except (ValueError, IndexError):
        pass
    print("\t".join(f))
PY
  stage "kept $(awk -F'\t' '$8 <= 4.5' $TMP/tlog-strict.tsv | wc -l) of $(wc -l < $TMP/tlog-strict.tsv) tlog clips"
fi

cp $TMP/v5/config.json $TMP/v5/norm.json $OUT/
START="--init $TMP/v5/model.bpk"; [ -s $OUT/model.bpk ] && START=--resume
stage "training ($START)"
# Guard: stop if tlog-dev PER is not below 70% by step 1000 (v5: ~65%).
( until grep -q "eval step 1000 " $OUT/log.txt 2>/dev/null || ! pgrep -x qv >/dev/null; do sleep 60; done
  per=$(grep "eval step 1000 " $OUT/log.txt 2>/dev/null | sed -E 's/.* ([0-9.]+)%.*/\1/')
  if [ -n "$per" ] && ! python3 -c "import sys; sys.exit(0 if $per < 70 else 1)"; then
    stage "GUARD: tlog-dev PER $per% at step 1000: stopping"; pkill -x qv
  fi ) &
$QV train --device cuda --run $OUT --feats $TMP/feats-pro,$TMP/feats-tlog,$TMP/feats-tlog,$TMP/feats-dev \
  --valid-reciters tlogdev $START --scores $TMP/tlog-strict.tsv --max-unit-loss 4.5 \
  --steps 60000 --warmup 1000 --lr 6e-4 --max-frames 32000 --eval-every 1000 --keep-ckpts --max-hours ${HOURS:-10} \
  --stream-only --chunks 8 --lefts 8 --level-match --room-aug 0.5 --noise-snr 0,30 --mumble 0.15 --tempo 0.7,1.4 2>&1 | grep --line-buffered -vE "^\s*$" | tail -n 20
stage "training stopped"
