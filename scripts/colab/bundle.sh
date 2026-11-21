#!/usr/bin/env bash
# The folder to upload to Google Drive as MyDrive/quran-voice/upload: the source (no data, runs, builds or extension
# engines), a model to start from and the run script. No QF-derived data: the run makes its reference from the public
# quran.com API. bundle.sh [out] [model run dir] [run script] [model folder in the bundle]; the defaults make run C's
# (v5, run-c.sh). Run E's: bundle.sh <out> <davg dir> scripts/colab/run-e.sh init.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${1:-data/colab/upload}; MODEL=${2:-runs/v5}; RUN=${3:-scripts/colab/run-c.sh}; AS=${4:-v5}
rm -rf "${OUT:?}" && mkdir -p "$OUT/$AS"
tar --exclude=./target --exclude=./data --exclude=./runs --exclude=./extension/engine --exclude=./web/node_modules \
  --exclude=./.git -czf "$OUT/quran-voice-src.tar.gz" .
cp "$MODEL/model.bpk" "$MODEL/config.json" "$MODEL/norm.json" "$OUT/$AS/"
cp "$RUN" "$OUT/"
md5sum "$OUT/$AS/model.bpk"
du -sh "$OUT" "$OUT"/*
