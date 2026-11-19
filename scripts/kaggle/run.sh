#!/usr/bin/env bash
# Run B on a Kaggle GPU notebook (T4/P100). Inputs: a private dataset with quran-voice-src.tar.gz
# and ref.json (Quran Foundation-derived: keep the dataset private). Outputs land in /kaggle/working.
# Usage in a notebook cell:  !bash /kaggle/input/<dataset>/run.sh /kaggle/input/<dataset>
set -euo pipefail
IN=${1:?input dataset dir}
WORK=/kaggle/working; TMP=/tmp/qv; mkdir -p $TMP $WORK/runs
export CARGO_HOME=$TMP/cargo RUSTUP_HOME=$TMP/rustup PATH=$TMP/cargo/bin:$PATH
[ -x $TMP/cargo/bin/cargo ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
cd $TMP && rm -rf src && mkdir src && tar -xzf $IN/quran-voice-src.tar.gz -C src && cd src
cargo build --release -p qv --no-default-features --features cuda 2>&1 | tail -3
mkdir -p data && cp $IN/ref.json data/ref.json
curl -s "https://huggingface.co/api/datasets/tarteel-ai/everyayah/tree/main/data" | python3 -c "
import json,sys; [print(x['path']) for x in json.load(sys.stdin) if '/train-' in x['path']]" > shards.txt
# Every other shard (~66 shards, ~350 h); 4 parallel downloads, prep, delete parquet.
fetch() { p=$(sed -n "$(( $1 + 1 ))p" shards.txt); f=$TMP/$(basename $p)
  curl -sfL --retry 3 -o $f "https://huggingface.co/datasets/tarteel-ai/everyayah/resolve/main/$p" &&
  ./target/release/qv prep --out-dir $TMP/feats $f >/dev/null && rm -f $f; }
export -f fetch; export TMP
seq 0 2 131 | xargs -P 4 -I{} bash -c 'fetch {}'
ls $TMP/feats/*.json | wc -l
./target/release/qv train --device cuda --feats $TMP/feats --run $WORK/runs/b \
  --d-model 256 --d-ff 1024 --n-outer 4 --n-inner 8 --max-frames 48000 --lr 1.2e-3 \
  --steps 30000 --warmup 2000 --eval-every 1000 --max-hours 10.5 --full-context-steps 3000 --light-aug-steps 3000 2>&1 | tee $WORK/runs/b-stdout.txt
