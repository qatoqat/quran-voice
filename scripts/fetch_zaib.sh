#!/usr/bin/env bash
# Per-ayah recitations from zaibihassan/Quranic-Recitation-Data (Apache-2.0) for more voices.
# Opus is converted to 16 kHz WAV with ffmpeg (data prep only); features are made in Rust.
# Held out, never fetched here: Abdallah Abdal, Muhammad Jibreel, Khalid al-Qahtani, Ayman Suwaid.
# Usage: scripts/fetch_zaib.sh N "Reciter (Murattal)" ...
set -euo pipefail
cd "$(dirname "$0")/.."
N=$1; shift
BASE="https://huggingface.co/datasets/zaibihassan/Quranic-Recitation-Data/resolve/main"
for R in "$@"; do
  slug=$(echo "$R" | tr -c 'A-Za-z0-9' '_' | sed 's/_*$//')
  out=data/feats-zaib/$slug
  [ -f "$out.json" ] && { echo "skip $R"; continue; }
  dir=data/zaib/$slug; mkdir -p "$dir"
  enc=$(python3 -I -c "import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1]))" "$R")
  python3 -I -c "
import json, random
r = json.load(open('data/ref.json'))
keys = [(v['surah'], v['ayah']) for v in r['verses']]
random.Random('$slug').shuffle(keys)
for s, a in keys[:$N]: print(f'{s:03d} {s:03d}{a:03d}')" | \
  # sh -c positional: $0=dir $1=BASE $2=encoded reciter, then xargs adds $3=sss $4=sssaaa.
  xargs -P 8 -n 2 sh -c 'f="$0/$4.wav"; [ -s "$f" ] || { curl -4 -sfL "$1/$2/Verses/$3/$4.opus" -o "$f.opus" && ffmpeg -loglevel error -y -i "$f.opus" -ac 1 -ar 16000 "$f" && rm -f "$f.opus"; } || true' "$dir" "$BASE" "$enc" 2>/dev/null || true
  ./target/release/qv prep-dir "$dir" --reciter "$slug" --out "$out"
done
