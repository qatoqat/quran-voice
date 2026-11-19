#!/usr/bin/env bash
# Run B on a Colab T4: build with CUDA, reference from the public quran.com API, EveryAyah features,
# then train. Checkpoints go to Google Drive when it is mounted, so a disconnect loses little.
# Usage (Colab cell): !bash /content/qv/scripts/colab/run.sh
set -euo pipefail
SRC=/content/qv; TMP=/content/tmp; mkdir -p $TMP
OUT=/content/drive/MyDrive/quran-voice; [ -d /content/drive/MyDrive ] || OUT=/content/out; mkdir -p $OUT/runs
export PATH=$HOME/.cargo/bin:$PATH
# cpal (live mic) needs ALSA headers to build
dpkg -s libasound2-dev >/dev/null 2>&1 || apt-get -qq install -y libasound2-dev pkg-config >/dev/null
command -v cargo >/dev/null || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
cd $SRC
echo "== build"; cargo build --release -p qv --no-default-features --features cuda 2>&1 | tail -2
mkdir -p data
[ -s data/ref.json ] || ./target/release/qv ref --from-api | tail -1
curl -s "https://huggingface.co/api/datasets/tarteel-ai/everyayah/tree/main/data" | python3 -c "
import json,sys; [print(x['path']) for x in json.load(sys.stdin) if '/train-' in x['path']]" > $TMP/shards.txt
fetch() { p=$(sed -n "$(( $1 + 1 ))p" $TMP/shards.txt); f=$TMP/$(basename $p); s=$TMP/feats/$(basename $p .parquet)
  [ -s $s.json ] && return
  curl -sfL --retry 3 -o $f "https://huggingface.co/datasets/tarteel-ai/everyayah/resolve/main/$p" &&
  ./target/release/qv prep --out-dir $TMP/feats $f >/dev/null && rm -f $f; echo "shard $1"; }
export -f fetch; export TMP
echo "== data"; seq 1 3 131 | xargs -P 3 -I{} bash -c 'fetch {}' | tail -3
ls $TMP/feats/*.json | wc -l
RESUME=; [ -s $OUT/runs/c/model.bpk ] && RESUME=--resume
echo "== train"
./target/release/qv train --device cuda --feats $TMP/feats --run $OUT/runs/c $RESUME \
  --d-model 256 --d-ff 1024 --n-outer 4 --n-inner 8 --max-frames 48000 --lr 1.2e-3 \
  --steps 30000 --warmup 2000 --eval-every 500 --max-hours 11 \
  --full-context-steps 3000 --light-aug-steps 3000 2>&1 | grep --line-buffered -vE "^\s*$" | tee -a $OUT/runs/c-stdout.txt
