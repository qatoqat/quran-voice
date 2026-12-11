#!/usr/bin/env bash
# Run D on a Colab GPU: v8d's recipe at scale, with fast reading (Fable, 21 Nov). From v8d-avg (upload/init),
# professional recitation (listed twice: ~18% of the hours) plus every Tarteel phone shard but the held-out
# ones (00021/00041/00061/00072 test, 00050/00068 dev), with real left context (35% after the tail of the
# previous ayah, 9% after the whole previous ayah), pauses made of the clips' own silence, strict CTC edges
# (free edges moved the pointer inside the user's pauses: v8c 31/14 against v8d 2/0), the pace filter only
# (0.10-0.35 s per unit), room/mic augmentation, noise down to 0 dB SNR, mumbling, level matching and tempo
# 0.7-2.0, drawn evenly per item (a third of the training audio is faster than 1.4x; the cached binary has no
# other way to draw it). The benches' reciters (Khaalid al-Qahtaanee, Muhammad Jibreel) are validation only.
#
#   !bash /content/drive/MyDrive/quran-voice/upload/run-d.sh build    on a CPU runtime: builds and caches
#                                                                    the CUDA binary (~40 min), no GPU used
#   !bash /content/drive/MyDrive/quran-voice/upload/run-d.sh          on a T4: starts the run in the background
#   !bash /content/drive/MyDrive/quran-voice/upload/run-d.sh status   stage, last log lines, GPU
#
# Logs and checkpoints go to MyDrive/quran-voice/runs/d, so a disconnect loses little: running it again
# resumes from the last checkpoint, and the learning rate anneals over the hours of all sessions.
set -euo pipefail
UP=${UP:-/content/drive/MyDrive/quran-voice/upload}
OUT=/content/drive/MyDrive/quran-voice/runs/d
CACHE=${CACHE:-/content/drive/MyDrive/quran-voice/cache}
SRC=/content/qv; TMP=/content/tmp; QV=$SRC/target/release/qv
HOURS=${HOURS:-3}
TEMPO=${TEMPO:-0.7,2.0}
RATE=1.5   # the fast dev set: the dev clips at this tempo
mkdir -p $TMP/feats-pro $TMP/feats-tlog $TMP/feats-dev $TMP/feats-fast $OUT
stage() { echo "$(date +%H:%M:%S) $*" | tee -a $OUT/stage.txt; }

setup_build() {
  stage "setup"
  mkdir -p $CACHE
  KEY=$(sha256sum $UP/quran-voice-src.tar.gz | cut -c1-12)
  if [ ! -x $QV ] || [ "$(cat $SRC/.key 2>/dev/null)" != "$KEY" ]; then
    mkdir -p $SRC && tar -xzf $UP/quran-voice-src.tar.gz -C $SRC && rm -f $QV
    if [ -s $CACHE/qv-cuda-$KEY.ok ]; then
      mkdir -p $(dirname $QV) && cp $CACHE/qv-cuda-$KEY $QV && chmod +x $QV
      stage "build: the cached one ($KEY)"
    else
      export CARGO_HOME=$TMP/cargo RUSTUP_HOME=$TMP/rustup PATH=$TMP/cargo/bin:$PATH
      [ -x $TMP/cargo/bin/cargo ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null
      stage "build (CUDA)"
      (cd $SRC && CARGO_PROFILE_RELEASE_DEBUG=0 cargo build --release -p qv --no-default-features --features cuda 2>&1 | tail -n 3)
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
  tail -n 4 $OUT/stage.txt 2>/dev/null; tail -n 3 $OUT/log.txt 2>/dev/null
  grep "eval step" $OUT/log.txt 2>/dev/null | grep -v onsets | tail -n 3
  grep "mid-stream onsets" $OUT/log.txt 2>/dev/null | tail -n 1 | cut -c1-200
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null || echo "no GPU"
  [ -f $TMP/pid ] && kill -0 "$(cat $TMP/pid)" 2>/dev/null && echo "running (pid $(cat $TMP/pid))" || echo "not running"
  exit 0 ;;
start)
  if [ -f $TMP/pid ] && kill -0 "$(cat $TMP/pid)" 2>/dev/null; then echo "already running (pid $(cat $TMP/pid))"; exit 0; fi
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "no GPU: Runtime > Change runtime type > T4 GPU"; exit 1; }
  [ -s $UP/init/model.bpk ] || { echo "no $UP/init/model.bpk (the base to start from)"; exit 1; }
  nohup bash "$0" work >> $OUT/stdout.txt 2>&1 &
  echo $! > $TMP/pid; echo "started (pid $!); progress: bash $0 status"; exit 0 ;;
work) ;;
*) echo "usage: $0 [build|start|status]"; exit 1 ;;
esac

setup_build
cd $SRC
mkdir -p data $TMP/init && cp $UP/init/* $TMP/init/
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
  PRO=${PRO_SHARDS:-16}; TLOG=${TLOG_SHARDS:-80}
  avail=$(df --output=avail -BG /content | tail -n 1 | tr -dc 0-9)
  fit=$(( (avail - PRO - 10) * 10 / 7 ))
  [ $TLOG -le $fit ] || { TLOG=$fit; stage "disk: $avail GB free, so $TLOG tlog shards"; }
  seq 0 $(( $(wc -l < $TMP/pro.txt) / PRO )) $(( $(wc -l < $TMP/pro.txt) - 1 )) | head -$PRO | xargs -P 4 -I{} bash -c 'pro {}'
  python3 -c "
n=$TLOG; print(' '.join(map(str, sorted({round(i*79/n) for i in range(n)} - {21, 41, 50, 61, 68, 72}))))" | tr ' ' '\n' | xargs -P 4 -I{} bash -c 'tlog {} $TMP/feats-tlog'
  # The two dev shards: validation during training and the amateur dev bench at the end (kept as audio).
  for n in 00050 00068; do
    dev=$TMP/clean-$n.parquet
    [ -s $dev ] || hf "deepdml/tlog-clean-sf16k/resolve/main/data/clean-$n.parquet" $dev
    $QV prep --out-dir $TMP/feats-dev --text-col label --reciter-col path $dev >/dev/null
  done
  sed -i 's/"reciter":"tlog"/"reciter":"tlogdev"/g' $TMP/feats-dev/*.json
  # The fast dev set: the dev clips of ordinary pace (3-8 units/s) played $RATE times faster, as training's
  # tempo augmentation makes them (data.rs `tempo`: log-mel frames interpolated at j * rate).
  python3 - $TMP/feats-dev $TMP/feats-fast $RATE <<'PY'
import glob, json, os, sys
import numpy as np
src, out, rate = sys.argv[1], sys.argv[2], float(sys.argv[3])
for f in sorted(glob.glob(os.path.join(src, '*.json'))):
    idx = json.load(open(f)); mm = np.memmap(f[:-5] + '.f16', dtype='<f2', mode='r')
    stem = os.path.join(out, os.path.basename(f)[:-5]); keep, off = [], 0
    with open(stem + '.f16', 'wb') as w:
        for u in idx:
            n = u['frames']
            if n == 0 or not 3.0 <= len(u['units']) / (n * 0.01) <= 8.0:
                continue
            x = np.asarray(mm[u['offset'] * 80:(u['offset'] + n) * 80], dtype=np.float32).reshape(n, 80)
            m = int(np.floor(n / rate)); p = np.arange(m, dtype=np.float32) * np.float32(rate)
            i = np.minimum(p.astype(np.int64), n - 1); k = np.minimum(i + 1, n - 1); a = (p - i)[:, None]
            w.write((x[i] * (1 - a) + x[k] * a).astype('<f2').tobytes())
            keep.append(dict(u, offset=off, frames=m)); off += m
    json.dump(keep, open(stem + '.json', 'w'))
PY
  stage "features: $(du -sh $TMP/feats-pro | cut -f1) pro, $(du -sh $TMP/feats-tlog | cut -f1) tlog, $(du -sh $TMP/feats-dev | cut -f1) dev, $(du -sh $TMP/feats-fast | cut -f1) dev at ${RATE}x"
  touch $TMP/data-done
fi

# The pace filter alone (Fable): phone clips whose length per unit is implausible are cut or mislabelled.
python3 - $TMP/feats-tlog > $TMP/pace.tsv <<'PY'
import glob, json, os, sys
for f in sorted(glob.glob(os.path.join(sys.argv[1], '*.json'))):
    stem = os.path.basename(f)[:-5]
    for i, u in enumerate(json.load(open(f))):
        n = max(len(u['units']), 1)
        if not 0.10 <= u['frames'] * 0.01 / n <= 0.35:
            print(f"{stem}\t{i}\ttlog\t{u['surah']}\t{u['ayah_from']}\t{u['frames']}\t{n}\t99\t0")
PY
stage "pace filter drops $(wc -l < $TMP/pace.tsv) tlog clips"

dev_score() {  # <model.bpk> [feats dir] -> "PER head" on the dev shards (or the fast dev set)
  rm -rf $TMP/score && mkdir -p $TMP/score && cp $TMP/init/config.json $TMP/init/norm.json $TMP/score/
  $QV train --device cuda --run $TMP/score --feats ${2:-$TMP/feats-dev} --valid-reciters none --init $1 \
    --level-match --score-out $TMP/score/dev.tsv >/dev/null 2>&1
  python3 -c '
import sys
e = n = k = h = 0
for l in open(sys.argv[1]):
    r = l.rstrip("\n").split("\t"); err, u = int(r[8]), max(int(r[6]), 1); e += err; n += u; k += 1; h += err / u <= 0.30
print("%.2f %.1f" % (100 * e / max(n, 1), 100 * h / max(k, 1)))' $TMP/score/dev.tsv; }

cp $TMP/init/config.json $TMP/init/norm.json $OUT/
if [ ! -s $OUT/base.txt ]; then dev_score $TMP/init/model.bpk > $OUT/base.txt; fi
if [ ! -s $OUT/base-fast.txt ]; then dev_score $TMP/init/model.bpk $TMP/feats-fast > $OUT/base-fast.txt; fi
read base_per base_head < $OUT/base.txt
read fast_per fast_head < $OUT/base-fast.txt
stage "base on dev 50+68: PER $base_per%, head $base_head%; at ${RATE}x: PER $fast_per%, head $fast_head%"
START="--init $TMP/init/model.bpk"; [ -s $OUT/model.bpk ] && START=--resume
stage "training ($START, $HOURS h)"
mean() {  # <out dir> <checkpoints...>: their average, as a run directory
  mkdir -p $1 && cp $OUT/config.json $OUT/norm.json $1/ && $QV average --run $OUT --out $1/model.bpk "${@:2}" >/dev/null; }
# Gates on the dev shards (a checkpoint at peak rate is noisy: the second gate reads the mean of three).
#   step 1000: PER within base + 6 (breakage)
#   step 3000: mean of 2000/2500/3000: head at least base - 4 and PER within base + 3; Khaalid's first units
#              after a 0.8 s pause deleted at most 12% (v8d 3.6%; without the pauses v8b lost 29-38%)
( [ ! -s $OUT/gate-3000.txt ] || exit 0
  sleep 120
  until [ -s $OUT/ckpt-1000.bpk ] || ! pgrep -x qv >/dev/null; do sleep 60; done
  [ -s $OUT/ckpt-1000.bpk ] || exit 0
  sleep 30
  read per head < <(dev_score $OUT/ckpt-1000.bpk)
  stage "step 1000: dev PER $per%, head $head% (base $base_per% / $base_head%)"
  if python3 -c "import sys; sys.exit(0 if $per > $base_per + 6 else 1)"; then
    stage "GUARD: dev PER $per% at step 1000 (base $base_per%): stopping"; pkill -x qv; exit 0
  fi
  until [ -s $OUT/ckpt-3000.bpk ] || ! pgrep -x qv >/dev/null; do sleep 60; done
  [ -s $OUT/ckpt-3000.bpk ] || exit 0
  sleep 30
  mean $TMP/gate $OUT/ckpt-2000.bpk $OUT/ckpt-2500.bpk $OUT/ckpt-3000.bpk
  read per head < <(dev_score $TMP/gate/model.bpk)
  read fper fhead < <(dev_score $TMP/gate/model.bpk $TMP/feats-fast)
  onset=$(python3 -c "
import re, sys
m = re.search(r'eval step 3000 mid-stream[^\n]*?0\.8 s pause[^\n|]*?khaalid ([\d.]+)% of', open(sys.argv[1]).read()); print(m.group(1) if m else 0)" $OUT/log.txt)
  echo "$per $head $fper $fhead $onset" > $OUT/gate-3000.txt
  stage "gate at step 3000 (mean of 3): dev PER $per%, head $head% (base $base_per% / $base_head%); at ${RATE}x head $fhead% (base $fast_head%); Khaalid onsets $onset%"
  if python3 -c "import sys; sys.exit(0 if $head < $base_head - 4 or $per > $base_per + 3 or $onset > 12 else 1)"; then
    stage "GATE: head $head% (base $base_head% - 4), PER $per% (base $base_per% + 3) or onsets $onset% (12%): stopping"; pkill -x qv
  fi ) &
# 29 Nov 2026: --context/--concat/--gap/--gap-long dropped (they spliced a second clip into an item: a cut previous ayah,
# joins under 1 s, two tlog users); the run this script made used them (models.toml has its recipe).
$QV train --device cuda --run $OUT --feats $TMP/feats-pro,$TMP/feats-pro,$TMP/feats-tlog,$TMP/feats-dev \
  --valid-reciters tlogdev,khaalid_abdullaah_al-qahtaanee,muhammad_jibreel $START --scores $TMP/pace.tsv --max-unit-loss 4.5 \
  --steps 100000 --warmup 500 --lr 3e-4 --max-frames 32000 --eval-every 500 --onset-items 1000 --keep-ckpts --max-hours $HOURS \
  --anneal-hours $(python3 -c "print($HOURS - 0.25)") \
  --stream-only --chunks 8 --lefts 8 --level-match --room-aug 0.5 --noise-snr 0,30 --mumble 0.15 --tempo $TEMPO \
  --edge-pause 0.5,100 2>&1 | grep --line-buffered -vE "^\s*$" | tail -n 20
stage "training stopped"
grep -q "GATE\|GUARD" $OUT/stage.txt && exit 0
# The last 4 checkpoints are the last 2000 steps or fewer, at a low rate.
last=$(ls $OUT/ckpt-*.bpk | sed -E 's/.*ckpt-([0-9]+).bpk/\1/' | sort -n | tail -n 4 | sed "s|^|$OUT/ckpt-|; s|$|.bpk|")
mean $OUT/avg $last
read per head < <(dev_score $OUT/avg/model.bpk)
read fper fhead < <(dev_score $OUT/avg/model.bpk $TMP/feats-fast)
stage "averaged last 4: dev PER $per%, head $head% (base $base_per% / $base_head%); at ${RATE}x: PER $fper%, head $fhead% (base $fast_per% / $fast_head%)"
{ grep "mid-stream onsets" $OUT/log.txt | tail -n 1 | cut -c1-260 | tee -a $OUT/stage.txt; } || true
stage "amateur dev bench: $($QV bench-amateur --run $OUT/avg --parquet $TMP/clean-00050.parquet,$TMP/clean-00068.parquet --draws 3 --visible | tail -n 1)"
# The same bench for the base, on this binary's tracker (older than the local one, and without a blank offset).
stage "amateur dev bench, base: $($QV bench-amateur --run $TMP/init --parquet $TMP/clean-00050.parquet,$TMP/clean-00068.parquet --draws 3 --visible | tail -n 1)"
