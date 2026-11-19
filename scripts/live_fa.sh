#!/usr/bin/env bash
# False alarms of the live checker on clean professional recitation (dumped bench scenarios).
cd "$(dirname "$0")/.."
total=0; secs=0
for f in data/bench/scenarios/*.wav; do
  n=$(RAYON_NUM_THREADS=4 ./target/release/qv listen --run ${RUN:-runs/v3} --file "$f" --fast --port 8798 2>/dev/null | grep -oE '"kind":"[a-z]+"' | wc -l)
  d=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f")
  total=$((total + n)); secs=$(python3 -c "print($secs + $d)")
  [ "$n" -gt 0 ] && echo "$n  $(basename "$f")"
done
python3 -c "print(f'clean: {$total} findings in {$secs/60:.1f} min = {$total/($secs/300):.2f} per 5 min')"
