#!/usr/bin/env bash
# Download EveryAyah parquet shards, extract features, delete the parquet.
# Usage: scripts/fetch_everyayah.sh <shard index>...
set -euo pipefail
cd "$(dirname "$0")/.."
list=data/everyayah/train_shards.txt
for i in "$@"; do
  p=$(sed -n "$((i+1))p" "$list"); f=data/everyayah/$(basename "$p"); stem=data/feats/$(basename "$p" .parquet)
  [ -f "$stem.json" ] && { echo "skip $i"; continue; }
  [ -f "$f" ] || curl -sfL --retry 3 -o "$f.part" "https://huggingface.co/datasets/tarteel-ai/everyayah/resolve/main/$p" && mv "$f.part" "$f" 2>/dev/null || true
  start=$(date +%s)
  ./target/release/qv prep "$f" && rm -f "$f"
  echo "shard $i done in $(( $(date +%s) - start ))s"
done
