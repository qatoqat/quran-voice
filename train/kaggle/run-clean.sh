#!/usr/bin/env bash
# run-gpu.sh for the clean model: the reference comes with the dataset (Tanzil's text and the open tajweed annotations),
# nothing is read from quran.com, audio is only from datasets that state a licence (clean-shards.txt), and there is no
# exclusion list and no starting model (both came from models trained on other labels): base.qvw holds the mel
# normalization alone. MODE=prep with SAVE=1 writes features; MODE=arms trains (see run-gpu.sh's notes for the knobs:
# ARMS, X_<arm>, INIT_<arm>, DEADLINE, KEEP_EVERY, AVG_N, RESUME).
# Usage in the kernel: bash run-clean.sh /kaggle/input/<dataset>
set -euo pipefail
IN=$(cd "${1:?input dataset dir}" && pwd)
MODE=${MODE:-loader}; LIMIT=${LIMIT:-}; T0=$(date +%s)
OUT=${OUT:-/kaggle/working/qv}; T=${TMPQ:-/tmp/qv}; SRC=$T/src; BIN=${BIN:-$SRC/target/release/qv-gpu-train}
FLAGS="--valid-reciters tlogdev,khaalid_abdullaah_al-qahtaanee,muhammad_jibreel --lr 1e-4 --stream-only --lefts 8,16
  --level-match --room-aug 0.5 --noise-snr 0,30 --mumble 0.15 --vtlp-inband --tempo 0.9,1.1 --tempo-keep 0.3
  --tempo-keep-words 5 --edge-pause 0.5,300 --breath 0.5 --pause-blank 1.0,4 --seed 8 --chunks 4,8 --mic-noise 0.5,10,20
  --exclude-reciters ayat-12-1-2020,ayyoub-ayat,muhanna-ayat,الحذيفي-ايات"
# fawazahmed0/quran-audio's four "-ayat" folders (qurancomplex.gov.sa sets) state no riwayah, and the Complex also
# published Qalun and Warsh readings: they are kept out of training (docs/CLEAN.md).
# Round 2: every item is one whole clip with pauses around it (the trainer has no --context/--concat: a1's 0.4,2,6 /
# 0.15 cut the previous ayah, joined clips across pauses under 1 s and, for tlog, across two users); time-stretch
# 0.9-1.1x (gb's lineage: 0.8-2.0x). Every arm drops the utterances of exclude.tsv (IDs only, data/dq's list).
MAXF=${MAXF:-32000}
mkdir -p "$OUT" "$T/dl"
FETCH=$OUT/fetch.log
# The held-out readers' names for the shell's own check (rare surnames alone, common ones with the first name).
HELD_RE='kalbani|baleela|balil|abkar|akhdar|rifa3i|nab(i|ee)l.?(ar.?|al.?)?rifa|jibree?l|jibril|kha+l[ie]d.*qahta|ayman.*(sowaid|suwaid|swaid|swed)'
HELD_RE+='|abd[au]ll?a+h?.?abdal($|[^l])|ghailan|ghaylan|diban|deban|dukhin|dukhain|kameny|kameni|qarafi|ruzaiqi|rozayky|hamad.?(al.?)?sinan'
HELD_RE+='|ellhidan|luhaidan|lohaidan|luhaydan|ahmed.?(al.?)?haddad|mukhtar.?(al.?)?hajj?|wad(ee|ie|i|ih).*yamani'
stage() { echo "$(date +%H:%M:%S) +$(( $(date +%s) - T0 ))s $*" | tee -a "$OUT/stage.txt"; }
trap 'stage "STOP: line $LINENO failed: ${BASH_COMMAND%%$'\''\n'\''*}"' ERR
stage "flags: $(xargs <<< "$FLAGS")"
stage "run-gpu $MODE: $(nproc) CPUs ($(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)), $(free -g | awk '/Mem/ {print $2}') GB RAM, $(df -h --output=avail "$T" | tail -n 1 | xargs) free in $T"
command -v nvidia-smi > /dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sed 's/^/GPU: /' | tee -a "$OUT/stage.txt" || true
# The source and the build.
rm -rf "$SRC" && mkdir -p "$SRC"
if [ -d "$IN/qv-gpu-src" ]; then cp -r "$IN/qv-gpu-src/." "$SRC/"; else tar -xzf "$IN/qv-gpu-src.tar.gz" -C "$SRC"; fi
export CARGO_HOME=${CARGO_HOME:-$T/cargo} RUSTUP_HOME=${RUSTUP_HOME:-$T/rustup} PATH=${CARGO_HOME:-$T/cargo}/bin:$PATH
export RUSTFLAGS="-C target-cpu=native"
if ! command -v cargo > /dev/null; then
  stage "rustup"
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal > /dev/null 2>&1
fi
if [ "${SKIP_BUILD:-0}" = 1 ]; then stage "build skipped: $BIN"; else   # SKIP_BUILD=1 BIN=...: a local test of the script
stage "build ($(cargo --version))"
b0=$(date +%s)
(cd "$SRC" && CARGO_PROFILE_RELEASE_DEBUG=0 cargo build --release -p qv-gpu-train -p qv-nn-gpu > "$OUT/build.txt" 2>&1) || { tail -n 30 "$OUT/build.txt"; stage "STOP: build failed"; exit 1; }
stage "built in $(( $(date +%s) - b0 )) s"
fi
if [ "${CHECK:-0}" = 1 ]; then
  "$SRC/target/release/qv-nn-gpu" check --quick > "$OUT/check.txt" 2>&1 || { tail -n 20 "$OUT/check.txt"; stage "STOP: qv-nn-gpu check failed"; exit 1; }
  stage "check: $(grep -c PASS "$OUT/check.txt") PASS, $(grep -c FAIL "$OUT/check.txt") FAIL"
fi
mkdir -p "$SRC/data"; R=$SRC/data/ref.json; cp "$IN/ref-clean.json" "$R"
export BIN R T FETCH LOCAL=${LOCAL:-}
# clean-shards.txt lines: <folder> tlog|qa <path in the dataset>; <folder> zaib <slug> <n>.
awk -v lim="$LIMIT" 'BEGIN { n = split(lim, a, ","); for (i = 1; i <= n; i++) { split(a[i], kv, "="); want[kv[1]] = kv[2] } }
  lim == "" || ($1 in want && seen[$1]++ < want[$1])' "$IN/clean-shards.txt" |
  awk -v part="${PART:-1/1}" 'NR == FNR { b[$0]; next } BEGIN { split(part, p, "/") }
    ($2 == "site" || $2 == "zaib") && ($3 in b) { next } (FNR - 1) % p[2] == p[1] - 1' "$IN/bench-reciters.txt" - > "$T/todo.txt"
! grep -qE 'clean-000(21|41|50|61|68|72)\.parquet' "$T/todo.txt" || { stage "STOP: an amateur bench shard is listed"; exit 1; }
stage "data: $(awk '{print $1}' "$T/todo.txt" | uniq -c | xargs)"
hf() { curl -sS -fL --retry 8 --retry-all-errors --retry-delay 15 "$@"; }
prep_hf() {  # <folder> <dataset> <path>
  local name f out; name=$(basename "$3"); out=$T/feats/$1; f=$T/dl/${1//\//_}/$name; mkdir -p "$out" "${f%/*}"
  [ -s "$out/${name%.parquet}.json" ] && return 0
  if [ -n "$LOCAL" ] && [ -s "$LOCAL/$name" ]; then ln -sf "$LOCAL/$name" "$f"
  elif ! hf -o "$f" "https://huggingface.co/datasets/$2/resolve/main/$3" 2>> "$FETCH"; then echo "FAILED $2 $3" >> "$FETCH"; rm -f "$f"; return 0; fi
  echo "$(date +%T) got $2 $3 $(stat -L -c %s "$f")" >> "$FETCH"
  local xs=(); [ "$2" = deepdml/tlog-clean-sf16k ] && xs=(--text-col label --reciter-col path)
  if [ "$2" = fawazahmed0/quran-audio ]; then
    flock "$T/prep.lock" "$BIN" prep-verses --reference "$R" --out-dir "$out" "$f" >> "$FETCH" 2>&1 || { echo "FAILED prep $3" >> "$FETCH"; rm -f "$out/${name%.parquet}.json"; }
  else flock "$T/prep.lock" "$BIN" prep --reference "$R" --out-dir "$out" "${xs[@]}" "$f" >> "$FETCH" 2>&1 || { echo "FAILED prep $3" >> "$FETCH"; rm -f "$out/${name%.parquet}.json"; }
  fi
  rm -f "$f"
}
zaib() {  # <folder> <slug> <n>: fetch_zaib.sh's sample (random.Random(slug) over the reference's verses). Every curl
  # has a time limit, and the Hugging Face fallback retries only what curl deems transient (429, 5xx): readers with no
  # Verses folder (only Full Surah) 404 on every clip, and --retry-all-errors made each 404 cost minutes (11 Dec prep-z).
  local out=$T/feats/$1 dir=$T/zaib/$2 name; mkdir -p "$out" "$dir"
  [ -s "$out/$2.json" ] && return 0
  name=$(awk -F '\t' -v s="$2" '$1 == s {print $2; exit}' "$T/zaib-names.txt")
  [ -n "$name" ] || { echo "FAILED zaib $2: not in the listing" >> "$FETCH"; return 0; }
  local enc; enc=$(python3 -I -c "import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1]))" "$name")
  python3 -I -c "
import json, random, sys
r = json.load(open(sys.argv[1])); keys = [(v['surah'], v['ayah']) for v in r['verses']]
random.Random(sys.argv[2]).shuffle(keys)
for s, a in keys[:int(sys.argv[3])]: print(f'{s:03d} {s:03d}{a:03d} {sys.argv[4]}')" "$R" "$2" "$3" "$(sed -E 's/[^A-Za-z0-9]+/-/g; s/-+$//' <<< "$name" | tr 'A-Z' 'a-z')" |
    xargs -P 12 -n 3 sh -c 'f="$0/$4.wav"; [ -s "$f" ] || { { curl -sfL --connect-timeout 15 --max-time 60 --retry 3 "https://cdn.mualim.app/$5/$3/$4.opus" -o "$f.opus" || curl -sfL --connect-timeout 15 --max-time 90 --retry 5 --retry-delay 20 "$1/$2/Verses/$3/$4.opus" -o "$f.opus"; } && ffmpeg -loglevel error -y -i "$f.opus" -ac 1 -ar 16000 "$f" && rm -f "$f.opus"; } || true' \
      "$dir" "https://huggingface.co/datasets/zaibihassan/Quranic-Recitation-Data/resolve/main" "$enc" 2>/dev/null || true
  flock "$T/prep.lock" "$BIN" prep-dir "$dir" --reference "$R" --reciter "$2" --out "$out/$2" >> "$FETCH" 2>&1 || echo "FAILED prep-dir $2" >> "$FETCH"
  rm -rf "$dir"
}
one() {  # a line of todo.txt
  case $2 in
  qa) prep_hf "$1" fawazahmed0/quran-audio "$3" ;;
  tlog) prep_hf "$1" deepdml/tlog-clean-sf16k "$3" ;;
  zaib) zaib "$1" "$3" "$4" ;;
  esac
}
export -f hf prep_hf zaib one
if [ -z "${FEATS:-}" ] && grep -q ' zaib ' "$T/todo.txt"; then   # slug -> the dataset's folder name, as fetch_zaib.sh made the slugs
  if [ -s "$IN/zaib-names.txt" ]; then cp "$IN/zaib-names.txt" "$T/zaib-names.txt"; else hf "https://huggingface.co/api/datasets/zaibihassan/Quranic-Recitation-Data/tree/main" | python3 -I -c "
import json, re, sys
for x in json.load(sys.stdin):
    if x['type'] == 'directory': print(re.sub(rb'_*$', b'', re.sub(rb'[^A-Za-z0-9]', b'_', (x['path'] + '\n').encode())).decode() + '\t' + x['path'])" > "$T/zaib-names.txt"; fi
fi
p0=$(date +%s)
if [ -n "${FEATS:-}" ]; then
  for root in ${FEATS//,/ }; do
    (cd "$root" && for d in $(awk '!s[$1]++ {print $1}' "$T/todo.txt"); do [ -d "$d" ] && find "$d" -maxdepth 1 \( -name '*.json' -o -name '*.f16' \); done; true) | while read -r f; do mkdir -p "$T/feats/${f%/*}"; ln -sf "$root/$f" "$T/feats/$f"; done
  done
  stage "linked $(find "$T/feats" -name '*.json' | wc -l) shards from $FEATS"
  if [ "${COPY_FEATS:-1}" = 1 ]; then   # /kaggle/input is slow for the loader's random reads (smoke run: 1.5 s of 1.8 s/step)
    # Copy within COPY_GB (default 68): the 11 Dec train2 copy of 118 GB failed after ~450 s at ~200 MB/s, so the
    # session's local disk holds ~85-90 GB whatever df says. Folders in COPY_ORDER go first; whatever is past the
    # budget stays a link into /kaggle/input (slow random reads), and a failed copy keeps its link.
    budget=$(( ${COPY_GB:-68} * 1024 * 1024 * 1024 )); used=0
    for d in ${COPY_ORDER:-} $(cd "$T/feats" && find . -mindepth 1 -type d -printf '%P\n' | sort); do
      [ -d "$T/feats/$d" ] || continue
      while IFS= read -r -d '' f; do
        sz=$(stat -L -c %s "$f"); [ $(( used + sz )) -le "$budget" ] || continue
        if cp "$(readlink "$f")" "$f.part" 2>> "$OUT/copy-errors.txt" && mv -f "$f.part" "$f"; then used=$(( used + sz )); else rm -f "$f.part"; fi
      done < <(find "$T/feats/$d" -maxdepth 1 -type l -print0)
    done
    stage "copied $(( used / 1024 / 1024 / 1024 )) GB of shards to local disk; $(find "$T/feats" -type l | wc -l) files left linked to /kaggle/input"
  fi
else
  stage "fetch and prep $(wc -l < "$T/todo.txt") entries"
  xargs -P 3 -L 1 bash -c 'one "$@"' _ < "$T/todo.txt" || true
fi
want=$(wc -l < "$T/todo.txt"); got=0
while read -r d kind p _; do
  case $kind in qa|tlog) s=$(basename "$p" .parquet) ;; *) s=$p ;; esac
  [ -s "$T/feats/$d/$s.json" ] && got=$((got + 1)) || echo "missing $d/$s" >> "$FETCH"
done < "$T/todo.txt"
stage "prepped $got of $want in $(( $(date +%s) - p0 )) s: $(du -sh "$T/feats" | cut -f1); $(df -h --output=avail "$T" | tail -n 1 | xargs) free"
if [ -n "${FEATS:-}" ]; then for root in ${FEATS//,/ }; do cat "$root/../feats.sha256"; done | sort -k 2 > "$OUT/feats.sha256"
else (cd "$T/feats" && find . -name '*.f16' -o -name '*.json' | sort | xargs sha256sum) > "$OUT/feats.sha256"; fi   # hashes only
DIRS=$(awk -v t="$T/feats" '!s[$1]++ {printf "%s%s/%s", (n++ ? "," : ""), t, $1}' "$T/todo.txt")
COMMON=(--dirs "$DIRS" --bench-list "$IN/bench-reciters.txt" --reference "$R" --init "$IN/base.qvw" --max-frames "$MAXF")
(cd "$SRC" && "$BIN" data "${COMMON[@]}" $FLAGS > "$OUT/data.txt")
stage "$(head -n 1 "$OUT/data.txt")"
# Round 2: the binary drops the bench reciters and shards and x6::HELD_OUT (data/dev2's readers, jumps2's test
# readers) from training and says so; no such line, no training.
grep -q '^HELD-OUT CHECK PASS' "$OUT/data.txt" || { stage "STOP: data.txt has no HELD-OUT CHECK PASS line"; exit 1; }
stage "$(grep '^HELD-OUT CHECK PASS' "$OUT/data.txt")"
# Checks that do not trust the binary's line: no kept reciter (the table before "excluded from training") is named like
# a held-out reader, and with the prepped features (FEATS: they hold feats-zaib) each dev2 reader was seen and dropped.
! awk '/^excluded from training/ { exit } { print }' "$OUT/data.txt" | grep -iE "$HELD_RE" ||
  { stage "STOP: a kept reciter is named like a held-out reader"; exit 1; }
bench() {  # [loader-bench flags]: the host loader alone, augmented, at 1..4 producers
  (cd "$SRC" && "$BIN" loader-bench "${COMMON[@]}" $FLAGS --producers "${BPROD:-1,2,3,4}" --batches "${BATCHES:-60}" "$@" | tee -a "$OUT/loader-bench.txt")
}
case $MODE in
prep)
  [ "${SAVE:-0}" = 1 ] && (cd "$T/feats" && find . -name '*.json') | while read -r f; do
    mkdir -p "$OUT/feats/${f%/*}" && mv "$T/feats/${f%.json}.f16" "$OUT/feats/${f%.json}.f16"
    python3 -I -c 'import json, sys
u = json.load(open(sys.argv[1]))
for x in u: x["units"] = []
json.dump(u, open(sys.argv[2], "w"), separators=(",", ":"))' "$T/feats/$f" "$OUT/feats/$f"
  done
  [ "${SAVE:-0}" = 1 ] && stage "saved $(find "$OUT/feats" -name '*.json' | wc -l) shards without targets: $(du -sh "$OUT/feats" | cut -f1)" ;;
loader|train)
  echo "== per-utterance noise" >> "$OUT/loader-bench.txt"; bench
  echo "== --noise-bank 60" >> "$OUT/loader-bench.txt"; bench --noise-bank 60
  (cd "$SRC" && "$BIN" loader-bench "${COMMON[@]}" $FLAGS --producers 1 --batches 30 --no-aug | tail -n 1 | sed 's/^/no aug: /' | tee -a "$OUT/loader-bench.txt")
  stage "loader bench done"
  # ARMS: path:producers:noise-bank seconds:steps, one training run each on GPU 0 (DEVICE).
  [ "$MODE" = train ] && for arm in ${ARMS:-tc:3:60:200}; do
    IFS=: read -r gp np nb st <<< "$arm"; d=$OUT/train-$gp-p$np-b$nb
    stage "train $arm"
    (cd "$SRC" && "$BIN" train "${COMMON[@]}" $FLAGS --dir "$d" --device "${DEVICE:-cuda:0}" --path "$gp" --noise-bank "$nb" \
      --r 0,1,2 --r-weights 1,2,2 --steps "$st" --warmup 100 --log-every 10 --ckpt-every 1000000 \
      --threads "${THREADS:-2}" --producers "$np" --max-rss-mb 20000 2>&1 | grep -v '^ref:' | tail -n 30) || stage "train $arm failed"
    rm -f "$d"/ckpt-*.qvw
  done
  stage "$MODE done" ;;
arms)
  command -v nvidia-smi > /dev/null && { nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l "${GPU_UTIL_EVERY:-60}" > "$OUT/gpu-util.csv" 2>&1 & }
  arm() {  # name gpu steps producers bank: one arm, then its average, verify and trend
    local name=$1 gpu=$2 st=$3 np=$4 nb=$5 d=$OUT/train-$1 rs=() dev=cuda:$2 xv="X_$1" iv="INIT_$1" x init=()
    mkdir -p "$d"; [ "$gpu" = cpu ] && dev=cpu
    x=${!xv:-}; x=${x//@IN@/$IN}; x=${x//@OUT@/$OUT}; x=${x//@TEACHER@/${TEACHER:-none}}
    local kn=${KEEP_NEWEST:-${AVG_N:-4}} ke=${KEEP_EVERY:-1000}
    if [ -n "${!iv:-}" ]; then
      IFS=: read -r id ih iff isd <<< "${!iv}"
      "$BIN" init --out "$d/init.qvw" --norm-from "$IN/base.qvw" --d "$id" --heads "$ih" --ff "$iff" --seed "${isd:-1}" > "$d/init.txt" 2>&1 || { stage "arm $name: init failed: $(tail -n 1 "$d/init.txt")"; return; }
      init=(--init "$d/init.qvw")
    fi
    [ -n "${RESUME:-}" ] && [ -s "$RESUME/train-$name/step" ] && [ ! -s "$d/step" ] && { cp -a "$RESUME/train-$name/." "$d/"; }
    [ -s "$d/step" ] && rs=(--resume)
    if [ -s "$d/done" ]; then stage "arm $name: done at $(cat "$d/step") ($(cat "$d/done"))"; else
      local swf; swf=$(grep -oE -- '--switch[ =][^ ]+' <<< "$x" || true)
      if [ -n "$swf" ]; then   # the sw arm's gate: the data command with its --switch, before any step and the time left
        # shellcheck disable=SC2086
        (cd "$SRC" && "$BIN" data "${COMMON[@]}" $FLAGS $swf > "$d/switch.txt" 2>&1) || true
        grep -q '^SWITCH CHECK PASS' "$d/switch.txt" || { stage "FAIL: arm $name: no SWITCH CHECK PASS ($(grep -m1 'SWITCH CHECK' "$d/switch.txt" || tail -n 1 "$d/switch.txt"))"; return; }
        stage "arm $name: $(grep '^SWITCH CHECK PASS' "$d/switch.txt")"
      fi
      local left=$(( ${DEADLINE:-4800} - ($(date +%s) - T0) ))
      [ "$left" -ge "${MIN_LEFT:-120}" ] || { stage "FAIL: arm $name: no time left"; return; }
      if [[ $x == *@ANNEAL@* ]]; then
        local ah; ah=$(awk -v l="$left" -v m="${ANNEAL_MARGIN:-1200}" 'BEGIN { printf "%.3f", (l - m) / 3600 }')
        awk -v h="$ah" 'BEGIN { exit !(h > 0) }' || { stage "FAIL: arm $name: $left s left, too little to anneal"; return; }
        x=${x//@ANNEAL@/$ah}
      fi
      stage "train $name:$gpu:$st:$np:$nb for at most $left s${rs:+, resuming at $(cat "$d/step")} ${x:+(+ $x)}${init:+ from random ${!iv}}"
      echo "$x" > "$d/flags.txt"
      local rc=0
      # shellcheck disable=SC2086
      (cd "$SRC" && timeout "$left" "$BIN" train "${COMMON[@]}" $FLAGS --dir "$d" --device "$dev" --path tc --noise-bank "$nb" \
        --accum 2 --r 0,1,2 --r-weights 1,2,2 --steps "$st" --warmup 100 --ckpt-every 250 --log-every 10 --threads 1 \
        --producers "$np" --max-rss-mb 20000 --keep-newest "$kn" --keep-every "$ke" "${rs[@]}" $x "${init[@]}" 2>&1 | grep -v '^ref:' > "$d/out.$(date +%s).txt") || rc=$?
      stage "arm $name stopped at step $(cat "$d/step" 2>/dev/null || echo 0) (exit $rc)"
    fi
    if [[ $x == *--switch* ]]; then
      grep -q '^SWITCH CHECK PASS' "$d/data.txt" 2>/dev/null && stage "arm $name: trainer's $(grep -o '^SWITCH CHECK PASS: [^:]*: epoch 0 switches [0-9]* of [0-9]* items ([0-9.]*%' "$d/data.txt")" ||
        stage "FAIL: arm $name: the trainer's data.txt has no SWITCH CHECK PASS line"
    fi
    x=${x//@ANNEAL@/0}   # verify reads no schedule flags
    local last; last=$(cat "$d/step" 2>/dev/null || echo 0)
    [ "$last" -gt 0 ] || { stage "FAIL: arm $name: no checkpoint"; return 0; }
    local nck; nck=$(find "$d" -maxdepth 1 -name 'ckpt-*.qvw' | wc -l)
    stage "arm $name: $nck checkpoints on disk ($(du -sh "$d" | cut -f1)), $(grep -c '^pruned' "$d/log.txt" || true) prunes"
    (( nck <= kn + last / ke + 1 )) || stage "FAIL: arm $name: $nck checkpoints on disk, pruning keeps at most $(( kn + last / ke + 1 ))"
    [ -s "$d/done" ] || { stage "FAIL: arm $name cut off at step $last of $st (no done: not annealed), not averaged"; return 0; }
    local cks; cks=$(ls "$d"/ckpt-*.qvw 2>/dev/null | sed 's/.*ckpt-\([0-9]*\).qvw/\1/' | sort -n | awk -v l="$last" '$1 <= l' | tail -n "${AVG_N:-4}")
    # shellcheck disable=SC2046
    "$BIN" average --out "$d/avg.qvw" $(for c in $cks; do echo "$d/ckpt-$c.qvw"; done) > "$d/avg.txt" 2>&1 || stage "arm $name: average failed"
    # shellcheck disable=SC2086
    (cd "$SRC" && "$BIN" verify "${COMMON[@]}" $FLAGS --weights "$d/avg.qvw" --device "$dev" --rows 8000 $x 2>&1 | grep -v '^ref:' | tail -n 4 > "$d/verify.txt") || true
    awk '/^step [0-9]+ loss/ { l[n++] = $4; k[m++] = $6 } END { if (n < 2) { print "trend: too few log lines"; exit }
      w = n < 20 ? int(n / 2) : 10; for (i = 0; i < w; i++) { a += l[i]; b += l[n - 1 - i]; ka += k[i]; kb += k[n - 1 - i] }
      printf "trend: loss %.4f -> %.4f (first and last %d of %d lines), kd %.4f -> %.4f\n", a / w, b / w, w, n, ka / w, kb / w }' "$d/log.txt" > "$d/trend.txt"
    stage "arm $name: $(tail -n 1 "$d/verify.txt" 2>/dev/null) | $(cat "$d/trend.txt") | $(grep '^step' "$d/log.txt" | tail -n 1 | grep -o '[0-9.]* s/step' || true)"
    case " ${DECREASE:-} " in *" $name "*)
      awk '{ exit !($3 > $5) }' "$d/trend.txt" && stage "arm $name: loss falls (PASS)" || stage "FAIL: arm $name: loss does not fall"
      [ -z "${LOSS_MAX:-}" ] || { awk -v m="$LOSS_MAX" '{ exit !($5 <= m) }' "$d/trend.txt" && stage "arm $name: loss ends at or below $LOSS_MAX (PASS)" ||
        stage "FAIL: arm $name: loss ends above $LOSS_MAX (stuck on the blank plateau: not trained)"; } ;;
    esac
    grep -q "VERIFY PASS" "$d/verify.txt" 2>/dev/null || stage "FAIL: arm $name: verify did not pass"
    for f in "$d"/ckpt-*.qvw; do
      [ -e "$f" ] || continue; local n=${f##*/ckpt-}; n=${n%.qvw}
      (( n % ${KEEP_EVERY:-1000} == 0 || n > last - ${KEEP_LAST:-1000} || n == last )) || rm -f "$f"
    done
  }
  gpus=$(for a in $ARMS; do echo "${a#*:}" | cut -d: -f1; done | awk '!s[$0]++')
  pids=()
  for g in $gpus; do
    (for a in $ARMS; do IFS=: read -r name gpu st np nb <<< "$a"; [ "$gpu" = "$g" ] && arm "$name" "$gpu" "$st" "$np" "$nb"; done) &
    pids+=($!)
  done
  wait "${pids[@]}"   # the arms only: a bare wait also waited on nvidia-smi -l, which never ends (the kernel idled to its cap)
  pkill -f 'nvidia-smi --query-gpu' || true
  stage "arms done" ;;
esac
stage "end"
