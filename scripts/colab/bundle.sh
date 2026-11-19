#!/usr/bin/env bash
# The folder to upload to Google Drive as MyDrive/quran-voice/upload for scripts/colab/run-c.sh: the
# source (no data, runs, builds or extension engines), v5's weights, and the run script. No QF-derived
# data: the run makes its reference from the public quran.com API.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${1:-data/colab/upload}
rm -rf "$OUT" && mkdir -p "$OUT/v5"
tar --exclude=./target --exclude=./data --exclude=./runs --exclude=./extension/engine --exclude=./web/node_modules \
  --exclude=./.git -czf "$OUT/quran-voice-src.tar.gz" .
cp runs/v5/model.bpk runs/v5/config.json runs/v5/norm.json "$OUT/v5/"
cp scripts/colab/run-c.sh "$OUT/"
du -sh "$OUT" "$OUT"/*
