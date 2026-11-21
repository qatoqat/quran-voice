#!/usr/bin/env bash
# Run C's training data on this machine (the shards scripts/colab/run-c.sh fetches on Colab): 16
# professional shards of tarteel-ai/everyayah and 27 of deepdml/tlog-clean-sf16k into
# data/feats-c/{pro,tlog}, never the amateur bench's held-out shards (00021, 00041, 00050, 00061,
# 00068, 00072), and the held-out 00068 into data/feats-c/dev (reciter "tlogdev").
# Fetched parquets are deleted once prepared; tlog shards already in data/tlog are read in place.
# Prepared shards are skipped, so it resumes. ~32 GB to fetch, ~24 GB of features.
set -euo pipefail
cd "$(dirname "$0")/.."
QV=$PWD/target/release/qv; OUT=${OUT:-data/feats-c}; TMP=$OUT/download
mkdir -p $OUT/pro $OUT/tlog $OUT/dev $TMP
export QV OUT TMP RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-3}
# This host's IPv6 route is broken: IPv4 only.
hf() { curl -4 -sfL --retry 4 -o "$2.part" "https://huggingface.co/datasets/$1" && mv "$2.part" "$2"; }
pro() { local p f; p=$(sed -n "$(( $1 + 1 ))p" $OUT/pro.txt); f=$TMP/$(basename $p)
  [ -s $OUT/pro/$(basename $p .parquet).json ] && return
  hf "tarteel-ai/everyayah/resolve/main/$p" $f && $QV prep --out-dir $OUT/pro $f | tail -n 1; rm -f $f; }
tlog() { local n f; n=$(printf %05d $1); f=data/tlog/clean-$n.parquet
  [ -s $2/clean-$n.json ] && return
  if [ -s $f ]; then $QV prep --out-dir $2 --text-col label --reciter-col path $f | tail -n 1; return; fi
  f=$TMP/clean-$n.parquet
  hf "deepdml/tlog-clean-sf16k/resolve/main/data/clean-$n.parquet" $f && $QV prep --out-dir $2 --text-col label --reciter-col path $f | tail -n 1; rm -f $f; }
export -f hf pro tlog
[ -s $OUT/pro.txt ] || curl -4 -s "https://huggingface.co/api/datasets/tarteel-ai/everyayah/tree/main/data" | python3 -c "
import json,sys; [print(x['path']) for x in json.load(sys.stdin) if '/train-' in x['path']]" > $OUT/pro.txt
N=$(wc -l < $OUT/pro.txt); PRO=${PRO_SHARDS:-16}; TLOG=${TLOG_SHARDS:-28}
seq 0 $(( N / PRO )) $(( N - 1 )) | head -$PRO | xargs -P 4 -I{} bash -c 'pro {}'
python3 -c "n=$TLOG; print('\n'.join(map(str, sorted({round(i*79/n) for i in range(n)} - {21, 41, 50, 61, 68, 72}))))" | xargs -P 4 -I{} bash -c 'tlog {} $OUT/tlog'
tlog 68 $OUT/dev
sed -i 's/"reciter":"tlog"/"reciter":"tlogdev"/g' $OUT/dev/*.json
du -sh $OUT/pro $OUT/tlog $OUT/dev
