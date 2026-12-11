#!/usr/bin/env bash
# Run C on a Colab GPU: v5 fine-tuned for ordinary voices and reading speeds. Professional recitation
# plus Tarteel phone recordings (deepdml/tlog-clean-sf16k, fetched here; never the amateur bench's
# held-out shards 00021/00041/00050/00061/00068/00072, 00068 being tlog-dev), room/mic augmentation
# with noise down to 0 dB SNR and some mumbling (500 Hz low-pass), level matching, tempo 0.7-1.4 for
# slow (tarteel) and fast (hadr) readers, and a looser filter (v5 loss <= 4.5 per unit, 0.10-0.35 s
# per unit): v6 kept only clips v5 already heard (<= 2.5, half of them) and did not move the amateur
# bench (Fable, 20 Nov).
# The reference text comes from the public quran.com API; the source and v5 come from Drive
# (scripts/colab/bundle.sh makes the folder to upload as MyDrive/quran-voice/upload).
#
#   !bash /content/drive/MyDrive/quran-voice/upload/run-c.sh build    on a CPU runtime: builds and caches
#                                                                    the CUDA binary (~40 min), no GPU used
#   !bash /content/drive/MyDrive/quran-voice/upload/run-c.sh          on a T4: starts the run in the background
#   !bash /content/drive/MyDrive/quran-voice/upload/run-c.sh status   stage, last log lines, GPU
# (UP=<dir> if the bundle is elsewhere). A source change small enough to send as text goes beside the
# bundle as src.patch (`git diff` from the bundled tree), applied after unpacking.
#
# Everything is logged to MyDrive/quran-voice/runs/c2, where the checkpoints go too, so a disconnect
# loses little: running it again resumes from the last checkpoint.
set -euo pipefail
UP=${UP:-/content/drive/MyDrive/quran-voice/upload}
OUT=/content/drive/MyDrive/quran-voice/runs/c2
# Kept in Drive between sessions (a Colab machine starts empty): the built binary (keyed by the
# source), the reference text and v5's scores of the phone clips. The ~24 GB of features do not fit a
# free Drive, so the data is fetched and prepared again each session.
CACHE=${CACHE:-/content/drive/MyDrive/quran-voice/cache}
SRC=/content/qv; TMP=/content/tmp; QV=$SRC/target/release/qv
mkdir -p $TMP/feats-pro $TMP/feats-tlog $TMP/feats-dev $OUT
stage() { echo "$(date +%H:%M:%S) $*" | tee -a $OUT/stage.txt; }

setup_build() {
  stage "setup"
  mkdir -p $CACHE
  # Without a patch this is the tarball's own hash, as before.
  KEY=$({ cat $UP/quran-voice-src.tar.gz; [ ! -s $UP/src.patch ] || cat $UP/src.patch; } | sha256sum | cut -c1-12)
  if [ ! -x $QV ] || [ "$(cat $SRC/.key 2>/dev/null)" != "$KEY" ]; then
    # Unpacked over an earlier tree its target/ stays, so cargo rebuilds only what changed.
    mkdir -p $SRC && tar -xzf $UP/quran-voice-src.tar.gz -C $SRC && rm -f $QV
    [ ! -s $UP/src.patch ] || (cd $SRC && patch -p1 --forward < $UP/src.patch)
    if [ -s $CACHE/qv-cuda-$KEY.ok ]; then
      mkdir -p $(dirname $QV) && cp $CACHE/qv-cuda-$KEY $QV && chmod +x $QV
      stage "build: the cached one ($KEY)"
    else
      export CARGO_HOME=$TMP/cargo RUSTUP_HOME=$TMP/rustup PATH=$TMP/cargo/bin:$PATH
      [ -x $TMP/cargo/bin/cargo ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null
      stage "build (CUDA)"
      (cd $SRC && cargo build --release -p qv --no-default-features --features cuda 2>&1 | tail -n 3)
      strip -o $CACHE/qv-cuda-$KEY $QV && echo ok > $CACHE/qv-cuda-$KEY.ok
      stage "build cached ($KEY)"
    fi
    echo $KEY > $SRC/.key
  fi
}

case "${1:-start}" in
build) setup_build; exit 0 ;;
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
*) echo "usage: $0 [build|start|status]"; exit 1 ;;
esac

setup_build
cd $SRC
mkdir -p data $TMP/v5 && cp $UP/v5/* $TMP/v5/
[ -s data/ref.json ] || [ ! -s $CACHE/ref.json ] || cp $CACHE/ref.json data/ref.json
[ -s data/ref.json ] || { stage "reference from the quran.com API"; $QV ref --from-api | tail -n 1; cp data/ref.json $CACHE/ref.json; }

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
  # Fable (20 Nov): every tlog shard but the held-out ones (~0.67 GB of features each), fewer
  # professional ones; fewer tlog shards if the disk cannot hold them.
  PRO=${PRO_SHARDS:-12}; TLOG=${TLOG_SHARDS:-80}
  avail=$(df --output=avail -BG /content | tail -n 1 | tr -dc 0-9)
  fit=$(( (avail - PRO - 10) * 10 / 7 ))
  [ $TLOG -le $fit ] || { TLOG=$fit; stage "disk: $avail GB free, so $TLOG tlog shards"; }
  seq 0 $(( $(wc -l < $TMP/pro.txt) / PRO )) $(( $(wc -l < $TMP/pro.txt) - 1 )) | head -$PRO | xargs -P 4 -I{} bash -c 'pro {}'
  python3 -c "
n=$TLOG; print(' '.join(map(str, sorted({round(i*79/n) for i in range(n)} - {21, 41, 50, 61, 68, 72}))))" | tr ' ' '\n' | xargs -P 4 -I{} bash -c 'tlog {} $TMP/feats-tlog'
  # The held-out shard stays: the amateur bench strings its readings from its audio.
  dev=$TMP/clean-00068.parquet
  [ -s $dev ] || hf "deepdml/tlog-clean-sf16k/resolve/main/data/clean-00068.parquet" $dev
  $QV prep --out-dir $TMP/feats-dev --text-col label --reciter-col path $dev >/dev/null
  sed -i 's/"reciter":"tlog"/"reciter":"tlogdev"/g' $TMP/feats-dev/*.json
  stage "features: $(du -sh $TMP/feats-pro | cut -f1) pro, $(du -sh $TMP/feats-tlog | cut -f1) tlog, $(du -sh $TMP/feats-dev | cut -f1) dev"
  touch $TMP/data-done
fi

TLOG_KEY="v5-$(sha256sum $TMP/v5/model.bpk | cut -c1-8)-$(ls $TMP/feats-tlog/*.json | wc -l)"
[ -s $TMP/tlog.tsv ] || [ ! -s $CACHE/tlog-scores-$TLOG_KEY.tsv ] || cp $CACHE/tlog-scores-$TLOG_KEY.tsv $TMP/tlog.tsv
if [ ! -s $TMP/tlog-strict.tsv ]; then
  if [ ! -s $TMP/tlog.tsv ]; then
    stage "scoring tlog with v5"
    $QV train --device cuda --run $TMP/v5 --feats $TMP/feats-tlog --valid-reciters none --init $TMP/v5/model.bpk \
      --level-match --score-out $TMP/tlog.tsv >/dev/null
    cp $TMP/tlog.tsv $CACHE/tlog-scores-$TLOG_KEY.tsv
  fi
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
# Guards. Step 1000: tlog-dev PER below 70% (v5: ~65%; catches breakage). Step 3000 (Fable, 20 Nov):
# the share of tlog-dev clips the tracker can follow (PER <= 30%, the "head"; v5 18.3%) must not fall
# below 16% (v8a, which got worse where it matters while its mean PER improved).
( sleep 120  # training has started by then (before it there is no qv to watch)
  until grep -q "eval step 1000 " $OUT/log.txt 2>/dev/null || ! pgrep -x qv >/dev/null; do sleep 60; done
  per=$(grep "eval step 1000 " $OUT/log.txt 2>/dev/null | sed -E 's/.* ([0-9.]+)%.*/\1/')
  if [ -n "$per" ] && ! python3 -c "import sys; sys.exit(0 if $per < 70 else 1)"; then
    stage "GUARD: tlog-dev PER $per% at step 1000: stopping"; pkill -x qv; exit 0
  fi
  [ ! -s $OUT/gate-3000.txt ] || exit 0  # judged in an earlier session (this one resumed)
  until [ -s $OUT/ckpt-3000.bpk ] || ! pgrep -x qv >/dev/null; do sleep 60; done
  [ -s $OUT/ckpt-3000.bpk ] || exit 0
  sleep 30  # let the checkpoint finish writing
  mkdir -p $TMP/gate && cp $TMP/v5/config.json $TMP/v5/norm.json $TMP/gate/
  $QV train --device flex --run $TMP/gate --feats $TMP/feats-dev --valid-reciters none --init $OUT/ckpt-3000.bpk \
    --level-match --score-out $TMP/gate/dev.tsv >/dev/null 2>&1
  read per head < <(python3 -c '
import sys
e = n = k = h = 0
for l in open(sys.argv[1]):
    r = l.rstrip("\n").split("\t")
    err, u = int(r[8]), max(int(r[6]), 1)
    e += err; n += u; k += 1; h += err / u <= 0.30
print("%.2f %.1f" % (100 * e / max(n, 1), 100 * h / max(k, 1)))' $TMP/gate/dev.tsv)
  echo "$per $head" > $OUT/gate-3000.txt
  stage "gate at step 3000: tlog-dev PER $per%, head $head% (continue: PER <= 62 and head >= 18)"
  if python3 -c "import sys; sys.exit(0 if $head < 16 else 1)"; then
    stage "GATE: head $head% < 16% at step 3000: stopping"; pkill -x qv
  fi ) &
$QV train --device cuda --run $OUT --feats $TMP/feats-pro,$TMP/feats-tlog,$TMP/feats-tlog,$TMP/feats-dev \
  --valid-reciters tlogdev $START --scores $TMP/tlog-strict.tsv --max-unit-loss 4.5 \
  --steps 60000 --warmup 1000 --lr 6e-4 --max-frames 32000 --eval-every 1000 --keep-ckpts --max-hours ${HOURS:-10} \
  --anneal-hours $(python3 -c "print(${HOURS:-10} - 0.3)") \
  --stream-only --chunks 8 --lefts 8 --level-match --room-aug 0.5 --noise-snr 0,30 --mumble 0.15 --tempo 0.7,1.4 2>&1 | grep --line-buffered -vE "^\s*$" | tail -n 20
stage "training stopped"
# The headline: the pointer on amateur readings, a dev bench (v5, streaming like the listener: 39.9%
# ayah-correct, 37.2% wrong-locked). Models are ranked at home on the test shards (DESIGN §31).
dev=$TMP/clean-00068.parquet
[ ! -s $dev ] || stage "amateur bench: $($QV bench-amateur --run $OUT --parquet $dev --visible | tail -n 1)"
