#!/usr/bin/env bash
# Run C on a Kaggle GPU: the pointer model for ordinary voices. Fine-tunes v5 (so it starts past the CTC
# plateau that from-scratch CUDA runs never left, DESIGN §16) on professional recitation plus as much
# Tarteel user audio (deepdml/tlog-clean-sf16k, fetched here from Hugging Face) as the disk holds, with
# room/mic augmentation, level matching and Fable's strict filter (loss <= 2.5/unit, 0.10-0.35 s/unit).
# The amateur bench's held-out tlog shards (00021/00041/00050/00061/00068/00072) are never trained on;
# 00068 (surahs 81-83) is the validation set, as at home.
# Inputs (private dataset): quran-voice-src.tar.gz, ref.json (QF-derived: keep private), v5/{model.bpk,
# config.json,norm.json}. Outputs: /kaggle/working/runs/c (checkpoints, log), /kaggle/working/run-c.txt.
# Usage in the kernel: bash run-c.sh /kaggle/input/<dataset>   (TLOG_SHARDS, PRO_SHARDS, HOURS override)
set -euo pipefail
IN=${1:?input dataset dir}
WORK=/kaggle/working; TMP=/tmp/qv; OUT=$WORK/runs/c
mkdir -p $TMP/feats-pro $TMP/feats-tlog $TMP/feats-dev $OUT
exec > >(tee -a $WORK/run-c.txt) 2>&1
date; df -h /tmp $WORK | tail -2; nvidia-smi --query-gpu=name,memory.total --format=csv || echo "no GPU"
export CARGO_HOME=$TMP/cargo RUSTUP_HOME=$TMP/rustup PATH=$TMP/cargo/bin:$PATH
[ -x $TMP/cargo/bin/cargo ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
cd $TMP && rm -rf src && mkdir src && tar -xzf $IN/quran-voice-src.tar.gz -C src && cd src
cargo build --release -p qv --no-default-features --features cuda 2>&1 | tail -3
QV=$TMP/src/target/release/qv
mkdir -p data && cp $IN/ref.json data/ref.json
mkdir -p $TMP/v5 && cp $IN/v5/* $TMP/v5/

# Fetch a parquet shard, prep it into features, delete it (the disk holds features, not audio).
hf() { curl -sfL --retry 4 -o "$2" "https://huggingface.co/datasets/$1"; }
pro() { p=$(sed -n "$(( $1 + 1 ))p" $TMP/pro.txt); f=$TMP/$(basename $p)
  hf "tarteel-ai/everyayah/resolve/main/$p" $f && $QV prep --out-dir $TMP/feats-pro $f >/dev/null && rm -f $f; }
tlog() { n=$(printf %05d $1); f=$TMP/clean-$n.parquet
  hf "deepdml/tlog-clean-sf16k/resolve/main/data/clean-$n.parquet" $f &&
  $QV prep --out-dir $2 --text-col label --reciter-col path $f >/dev/null && rm -f $f; }
export -f hf pro tlog; export TMP QV
curl -s "https://huggingface.co/api/datasets/tarteel-ai/everyayah/tree/main/data" | python3 -c "
import json,sys; [print(x['path']) for x in json.load(sys.stdin) if '/train-' in x['path']]" > $TMP/pro.txt
PRO_SHARDS=${PRO_SHARDS:-16}; TLOG_SHARDS=${TLOG_SHARDS:-28}
seq 0 $(( $(wc -l < $TMP/pro.txt) / PRO_SHARDS )) $(( $(wc -l < $TMP/pro.txt) - 1 )) | head -$PRO_SHARDS | xargs -P 4 -I{} bash -c 'pro {}'
# tlog: shards spread over the 80, never the held-out ones.
python3 -c "
n=$TLOG_SHARDS; s=sorted({round(i*79/n) for i in range(n)} - {21, 41, 50, 61, 68, 72}); print(' '.join(map(str,s)))" | tr ' ' '\n' | xargs -P 4 -I{} bash -c 'tlog {} $TMP/feats-tlog'
tlog 68 $TMP/feats-dev
sed -i 's/"reciter":"tlog"/"reciter":"tlogdev"/g' $TMP/feats-dev/*.json
echo "features: $(du -sh $TMP/feats-pro | cut -f1) pro, $(du -sh $TMP/feats-tlog | cut -f1) tlog, $(du -sh $TMP/feats-dev | cut -f1) dev"; df -h /tmp | tail -1

# Strict filter: v5's per-unit loss <= 2.5 and a plausible pace (0.10-0.35 s/unit); others get loss 99.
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
echo "kept $(awk -F'\t' '$8 <= 2.5' $TMP/tlog-strict.tsv | wc -l) of $(wc -l < $TMP/tlog-strict.tsv) tlog clips"

# Fine-tune from v5. A guard stops the run if tlog-dev PER is not below 70% by step 1000 (v5: ~65%).
cp $TMP/v5/config.json $TMP/v5/norm.json $OUT/
$QV train --device cuda --run $OUT --feats $TMP/feats-pro,$TMP/feats-tlog,$TMP/feats-tlog,$TMP/feats-dev \
  --valid-reciters tlogdev --init $TMP/v5/model.bpk --scores $TMP/tlog-strict.tsv --max-unit-loss 2.5 \
  --steps 60000 --warmup 1000 --lr 6e-4 --max-frames 32000 --eval-every 1000 --keep-ckpts --max-hours ${HOURS:-9} \
  --stream-only --chunks 8 --lefts 8 --level-match --room-aug 0.5 &
train=$!
( until grep -q "eval step 1000 " $OUT/log.txt 2>/dev/null || ! kill -0 $train 2>/dev/null; do sleep 60; done
  per=$(grep "eval step 1000 " $OUT/log.txt | sed -E 's/.* ([0-9.]+)%.*/\1/')
  if [ -n "$per" ] && ! python3 -c "import sys; sys.exit(0 if $per < 70 else 1)"; then
    echo "GUARD: tlog-dev PER $per% at step 1000 (v5 ~65%): stopping"; kill $train
  fi ) &
wait $train || echo "training exited: $?"
date; ls -la $OUT | tail -5
