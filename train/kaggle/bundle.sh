#!/usr/bin/env bash
# Builds the private Kaggle dataset for run-clean.sh in <out dir>; uploads nothing. Usage: kaggle/bundle.sh <out dir> <base.qvw>
set -euo pipefail
TRAIN=$(cd "$(dirname "$0")/.." && pwd); D=${1:?out dir}; BASE=${2:?base.qvw}
S=$(mktemp -d); rm -rf "$D"; mkdir -p "$D" "$S/crates"
cp -r "$TRAIN"/crates/* "$S/crates/"; cp -r "$TRAIN/../crates/qv-text" "$S/crates/"; cp "$TRAIN/Cargo.lock" "$S/"
sed 's|"crates/qv-audio", |"crates/qv-text", "crates/qv-audio", |; s|\.\./crates/qv-text|crates/qv-text|' "$TRAIN/Cargo.toml" > "$S/Cargo.toml"
# The phonemizer's unit tests hold a few marked-up words from quran.com: they stay here.
P="$S/crates/qv-text/src/phonemize.rs"; sed -i '/^#\[cfg(test)\]$/,$d' "$P"
(cd "$S" && cargo metadata --offline --format-version 1 > /dev/null)
tar -C "$S" -czf "$D/qv-gpu-src.tar.gz" .; rm -rf "$S"
cp "$TRAIN/kaggle/run-clean.sh" "$TRAIN/kaggle/clean-shards.txt" "$TRAIN/kaggle/zaib-names.txt" "$TRAIN/../data/ref-clean.json" "$D/"; cp "$BASE" "$D/base.qvw"
(cd "$TRAIN/../../quran-voice" && "$TRAIN/target/release/qv-gpu-train" bench-list --out "$D/bench-reciters.txt")
printf '{ "title": "qv-clean-src", "id": "qwesdme/qv-clean-src", "licenses": [{ "name": "other" }] }\n' > "$D/dataset-metadata.json"
ls -la "$D"
