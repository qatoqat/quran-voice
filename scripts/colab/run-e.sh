#!/usr/bin/env bash
# Run E on a Colab T4 (Fable, 21 Nov; docs/DESIGN.md §37): run D's recipe from davg (upload/init, md5 11fa63f7), with
# stationary noise made through the features' own front end on every source (--mic-noise 0.5,5,20: half of the
# utterances brought down to a 1.2-3.4 kHz contrast of 5-20 dB, the far-microphone analysis' scale; noised utterances
# level-matched again), VTLP inside the band limit, about half of the items at 1.0x and the rest at 0.8-2.0x
# (--tempo-keep 0.3 plus the items the openings' rule and the fit check keep), openings of up to 5 words at 1.0x, all
# 73 Tarteel phone shards at every 2nd row (run D's hours, every surah), letter-only openings kept by the pace filter, a
# fixed seed and the learning rate annealed by step, so a run cut by a disconnect resumes where it stopped.
#
#   !bash /content/drive/MyDrive/quran-voice/upload/run-e.sh build    CPU runtime: builds and caches the CUDA binary
#                                                                    (~53 min), no GPU used
#   !bash /content/drive/MyDrive/quran-voice/upload/run-e.sh cache    the same CPU runtime: professional and dev
#                                                                    features into Drive (~12 GB download, ~10 min),
#                                                                    and one phone shard thinned and prepped as a canary
#   !bash /content/drive/MyDrive/quran-voice/upload/run-e.sh start    T4: starts or resumes the run in the background
#   !bash /content/drive/MyDrive/quran-voice/upload/run-e.sh follow   stage and training lines until the run ends
#   !bash /content/drive/MyDrive/quran-voice/upload/run-e.sh status   stage, last log lines, GPU
#
# Everything lives in MyDrive/quran-voice: upload/ (scripts/colab/bundle.sh's folder), cache/ (binary, reference,
# features) and runs/e. Nothing runs unless that Drive folder is mounted. Files written to the mount reach Drive later:
# after `build` and `cache`, run `from google.colab import drive; drive.flush_and_unmount()` in a cell before changing
# or closing the runtime. Replaced and deleted files count against the Drive quota until the Drive trash is emptied
# (each checkpoint leaves about 130 MB there). If anonymous downloads fail, put a Hugging Face token in a Colab secret
# and run `import os; from google.colab import userdata; os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')` in a Python
# cell first. HOURS (3.4) is one session's training time; a disconnect costs the steps since the last checkpoint (300)
# and, at the next start, the phone features (~35 min).
set -euo pipefail
DRIVE=${DRIVE:-/content/drive/MyDrive/quran-voice}
UP=$DRIVE/upload; CACHE=$DRIVE/cache; OUT=$DRIVE/runs/e
SRC=${SRC:-/content/qv}; TMP=${TMP:-/content/tmp}; QV=$SRC/target/release/qv
HOURS=${HOURS:-3.4}
STEPS=3600; SEED=5
RATE=1.5   # the fast dev set: the dev clips at this tempo
# The bundled .cargo/config.toml builds for the build machine's CPU (target-cpu=native), which can be newer than the T4's.
export RUSTFLAGS="-C target-cpu=x86-64-v3"
export HF_AUTH=${HF_TOKEN:+Authorization: Bearer $HF_TOKEN}
# 29 Nov 2026: --context/--concat/--gap/--gap-long dropped (they spliced a second clip into an item: a cut previous ayah,
# joins under 1 s, two tlog users); the run this script made used them (models.toml has its recipe).
FLAGS="--seed $SEED --valid-reciters tlogdev,khaalid_abdullaah_al-qahtaanee,muhammad_jibreel --max-unit-loss 4.5
  --lr 3e-4 --warmup 300 --steps $STEPS --max-frames 32000 --eval-every 300 --keep-ckpts --onset-items 1000
  --stream-only --chunks 8 --lefts 8 --level-match --room-aug 0.5 --noise-snr 0,30 --mumble 0.15 --vtlp-inband
  --mic-noise 0.5,5,20 --tempo 0.8,2.0 --tempo-keep 0.3 --tempo-keep-words 5
  --edge-pause 0.5,100"
[ -d "$UP" ] || { echo "no $UP: mount Google Drive and upload the folder scripts/colab/bundle.sh makes"; exit 1; }
LOG=$CACHE/stage-e.txt   # runs/e/stage.txt once runs/e is known to be this run's
mkdir -p "$CACHE" "$TMP"
stage() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }
FLUSH="before changing or closing this runtime, run in a Python cell: from google.colab import drive; drive.flush_and_unmount()"
FETCH=$TMP/fetch.log
export TMP QV FETCH

# Drive needs room for what a stage writes and for the trash its replaced files leave (counted until emptied).
room() {  # <GB> <stage>
  local avail; avail=$(df --output=avail -BG "$DRIVE" 2>/dev/null | tail -n 1 | tr -dc 0-9 || true)
  [ "${avail:-0}" -ge "$1" ] || { stage "STOP: ${avail:-?} GB free on Drive, $2 needs about $1: empty the Drive trash or make room"; exit 1; }
}

# The trainer renames each checkpoint file over the last; the Drive mount must do that before any GPU time goes on it.
probe() {
  local f=$CACHE/.probe
  { echo old > "$f" && echo new > "$f.part" && mv "$f.part" "$f" && [ "$(cat "$f")" = new ] && rm -f "$f"; } ||
    { stage "STOP: renaming a file over another on $CACHE failed"; exit 1; }
}

# The binary's key: what the build reads (Cargo files, crates, vendor, with a src.patch beside the tarball applied) and
# the target CPU, so a bundle whose scripts or docs changed keeps its binary.
setup_build() {
  [ -s "$UP/quran-voice-src.tar.gz" ] || { echo "no quran-voice-src.tar.gz in $UP"; exit 1; }
  local new=$TMP/src.new bin
  rm -rf "$new" && mkdir -p "$new" && tar -xzf "$UP/quran-voice-src.tar.gz" -C "$new"
  [ ! -s "$UP/src.patch" ] || (cd "$new" && patch -p1 --forward --quiet < "$UP/src.patch")
  KEY=$({ (cd "$new" && find Cargo.toml Cargo.lock crates vendor -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum); echo "$RUSTFLAGS"; } | sha256sum | cut -c1-12)
  if [ -x "$QV" ] && [ "$(cat "$SRC/.key" 2>/dev/null)" = "$KEY" ]; then rm -rf "$new"; return 0; fi
  rm -rf "$SRC" && mv "$new" "$SRC"
  bin=$CACHE/qv-cuda-$KEY
  if [ -s "$bin.ok" ]; then
    mkdir -p "$(dirname "$QV")" && cp "$bin" "$QV" && chmod +x "$QV"
    [ "$(sha256sum < "$QV" | cut -c1-64)" = "$(cat "$bin.ok")" ] ||
      { rm -f "$QV" "$bin.ok"; stage "STOP: the cached binary ($KEY) is not the one built (it never fully reached Drive): run 'bash $0 build' again"; exit 1; }
    stage "build: the cached one ($KEY)"
  elif [ "$1" = build ]; then
    export CARGO_HOME=$TMP/cargo RUSTUP_HOME=$TMP/rustup PATH=$TMP/cargo/bin:$PATH
    [ -x "$TMP/cargo/bin/cargo" ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null
    stage "build (CUDA, $RUSTFLAGS)"
    (cd "$SRC" && CARGO_PROFILE_RELEASE_DEBUG=0 cargo build --release -p qv --no-default-features --features cuda 2>&1 | tail -n 3)
    strip -o "$bin" "$QV" && sha256sum < "$bin" | cut -c1-64 > "$bin.ok"
    stage "build cached ($KEY); $FLUSH"
  else
    stage "no binary for this bundle ($KEY): run 'bash $0 build' on a CPU runtime first"; exit 1
  fi
  echo "$KEY" > "$SRC/.key"
}

# data/ref.json from the Drive cache, else from the public quran.com API (kept in the private Drive, never bundled).
reference() {
  mkdir -p "$SRC/data"
  [ -s "$SRC/data/ref.json" ] || [ ! -s "$CACHE/ref.json" ] || cp "$CACHE/ref.json" "$SRC/data/ref.json"
  [ -s "$SRC/data/ref.json" ] || { stage "reference from the quran.com API"; (cd "$SRC" && "$QV" ref --from-api | tail -n 1); cp "$SRC/data/ref.json" "$CACHE/ref.json"; }
}

curl_hf() { curl -sS -fL --retry 8 --retry-all-errors --retry-delay 15 ${HF_AUTH:+-H "$HF_AUTH"} "$@"; }
export -f curl_hf

# "path bytes" of every parquet file under <dataset>/<dir>.
hf_list() {
  curl_hf "https://huggingface.co/api/datasets/$1/tree/main/$2" | python3 -c "
import json, sys
for x in json.load(sys.stdin):
    if x['path'].endswith('.parquet'): print(x['path'], x.get('lfs', {}).get('size', x['size']))"
}

# The shard lists: 16 professional shards spread over the 132 (run D's), the 73 phone shards that are not the amateur
# bench's (test 00021/00041/00061/00072, dev 00050/00068), and the two dev shards.
lists() {
  hf_list tarteel-ai/everyayah data | grep '/train-' > "$TMP/pro-all.txt" || true
  local n; n=$(wc -l < "$TMP/pro-all.txt")
  [ "$n" -ge 16 ] || { stage "STOP: the everyayah listing has $n shards"; exit 1; }
  for i in $(seq 0 15); do sed -n "$(( 1 + i * (n / 16) ))p" "$TMP/pro-all.txt"; done > "$TMP/pro.txt"
  hf_list deepdml/tlog-clean-sf16k data | grep -E '/clean-[0-9]{5}\.parquet ' > "$TMP/tlog-all.txt" || true
  grep -vE '/clean-000(21|41|50|61|68|72)\.parquet ' "$TMP/tlog-all.txt" > "$TMP/tlog.txt" || true
  grep -E '/clean-000(50|68)\.parquet ' "$TMP/tlog-all.txt" > "$TMP/dev.txt" || true
  [ "$(wc -l < "$TMP/pro.txt")" = 16 ] && [ "$(wc -l < "$TMP/tlog.txt")" = 73 ] && [ "$(wc -l < "$TMP/dev.txt")" = 2 ] ||
    { stage "STOP: the datasets list $(wc -l < "$TMP/pro.txt") pro, $(wc -l < "$TMP/tlog.txt") phone, $(wc -l < "$TMP/dev.txt") dev shards (want 16, 73, 2)"; exit 1; }
}

# The key of the cached professional and dev features: what prep reads them with, the reference and the shard lists.
pkey() {
  { find "$SRC/crates/qv-audio/src" "$SRC/crates/qv-text/src" -type f | sort | xargs cat
    cat "$SRC/crates/qv/src/prep.rs" "$SRC/Cargo.lock" "$SRC/data/ref.json" "$TMP/pro.txt" "$TMP/dev.txt"; } | sha256sum | cut -c1-12
}

# One download, logged with its HTTP code, bytes and speed; a failure or a short file is logged and removed.
fetch() {  # <dataset path> <file> <bytes>
  local w rc got
  w=$(curl_hf -o "$2" -w '%{http_code} %{size_download} %{speed_download}' "https://huggingface.co/datasets/$1") && rc=0 || rc=$?
  got=$(stat -c %s "$2" 2>/dev/null || echo 0)
  if [ "$rc" = 0 ] && [ "$got" = "$3" ]; then echo "$(date +%T) ok $1 $w" >> "$FETCH"; return 0; fi
  echo "$(date +%T) FAILED $1: curl $rc, ${w:-no reply}, $got of $3 bytes" >> "$FETCH"; rm -f "$2"; return 1
}
# Prep into <dir>; a failed prep leaves no shard behind (its .json is written last).
prep() {  # <dir> <parquet> [prep flags]
  local stem; stem=$1/$(basename "$2" .parquet)
  (cd "$SRC" && "$QV" prep --out-dir "$1" "${@:3}" "$2" > /dev/null 2>> "$FETCH") || { echo "$(date +%T) FAILED prep $2" >> "$FETCH"; rm -f "$stem.json" "$stem.f16"; }
}
pro_shard() {  # <path> <bytes>
  local f; f=$TMP/dl/$(basename "$1")
  [ -s "$TMP/feats-pro/$(basename "$1" .parquet).json" ] && return 0
  fetch "tarteel-ai/everyayah/resolve/main/$1" "$f" "$2" && prep "$TMP/feats-pro" "$f"; rm -f "$f"
}
# A phone shard at every 2nd row (pyarrow; global row parity), prepped two at a time while four download.
tlog_shard() {  # <path> <bytes>
  local name f t; name=$(basename "$1"); f=$TMP/dl/$name; t=$TMP/thin/$name
  [ -s "$TMP/feats-tlog/${name%.parquet}.json" ] && return 0
  fetch "deepdml/tlog-clean-sf16k/resolve/main/$1" "$f" "$2" || return 0
  python3 -c "
import sys, pyarrow as pa, pyarrow.parquet as pq
src = pq.ParquetFile(sys.argv[1]); w = pq.ParquetWriter(sys.argv[2], src.schema_arrow); seen = kept = 0
for b in src.iter_batches(batch_size=256):
    keep = [i for i in range(b.num_rows) if (seen + i) % 2 == 0]; seen += b.num_rows; kept += len(keep)
    if keep: w.write_table(pa.Table.from_batches([b.take(pa.array(keep))]))
w.close(); print(sys.argv[1], seen, 'rows, kept', kept)" "$f" "$t" >> "$FETCH" 2>&1 || { echo "$(date +%T) FAILED thinning $name" >> "$FETCH"; rm -f "$f" "$t"; return 0; }
  rm -f "$f"
  flock "$TMP/prep.$(( 10#${name//[!0-9]/} % 2 )).lock" bash -c 'prep "$TMP/feats-tlog" "$1" --text-col label --reciter-col path' _ "$t"
  rm -f "$t"
}
export -f fetch prep pro_shard tlog_shard
export SRC

count() { find "$1" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l || true; }
bytes() { find "$1" -maxdepth 1 -type f -printf '%s\n' 2>/dev/null | awk '{ s += $1 } END { print s + 0 }' || true; }   # files only, whatever a directory weighs on Drive

# The cached features as Drive holds them now against the counts their .ok files took after the copy: an .ok file can
# reach Drive while a feature file never does.
cached() {
  local d
  for d in pro dev; do [ -s "$C/$d.ok" ] && [ "$(count "$C/$d") $(bytes "$C/$d")" = "$(cat "$C/$d.ok")" ] || return 1; done
}

# runs/e must be this run's: the same init, steps, seed, flags and features (run D's folder was nearly resumed with
# other flags). A new folder gets its run.json before anything else is written there.
guard() {
  local want; want=$(printf '{"init_md5": "%s", "steps": %d, "seed": %d, "pkey": "%s", "flags": "%s"}' "$INIT_MD5" "$STEPS" "$SEED" "$PKEY" "$(echo $FLAGS)")
  if [ -s "$OUT/run.json" ]; then
    [ "$(cat "$OUT/run.json")" = "$want" ] || { echo "$OUT is another run:"; cat "$OUT/run.json"; echo "this one: $want"; exit 1; }
  elif [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
    echo "$OUT holds files but no run.json: it is not this run's folder, move it away first"; exit 1
  else
    mkdir -p "$OUT" && echo "$want" > "$OUT/run.json"
  fi
  [ ! -s "$OUT/stopped" ] || { echo "run E was stopped: $(cat "$OUT/stopped")"; exit 1; }
  LOG=$OUT/stage.txt
}

init_md5() {
  [ -s "$UP/init/model.bpk" ] && [ -s "$UP/init/config.json" ] && [ -s "$UP/init/norm.json" ] || { echo "no davg in $UP/init (model.bpk, config.json, norm.json)"; exit 1; }
  INIT_MD5=$(md5sum "$UP/init/model.bpk" | cut -c1-32)
  case $INIT_MD5 in 11fa63f7*) ;; *) echo "$UP/init/model.bpk is not davg (md5 $INIT_MD5, want 11fa63f7...)"; exit 1 ;; esac
}

# The step runs/e resumes from, and whether its checkpoint is whole: qv train reads ckpt-<step>.bpk and optim-<step>.bpk,
# which the save of that step wrote before the step file (a Drive that lost an upload can still hold the step file).
checkpoint() {
  FROM=$(cat "$OUT/step" 2>/dev/null || echo 0)
  [ "$FROM" -gt 0 ] || return 0
  [ "$(stat -c %s "$OUT/ckpt-$FROM.bpk" 2>/dev/null || echo 0)" = "$(stat -c %s "$UP/init/model.bpk")" ] && [ -s "$OUT/optim-$FROM.bpk" ] ||
    { stage "STOP: runs/e is at step $FROM but ckpt-$FROM.bpk or optim-$FROM.bpk is missing or short there; not resuming"; exit 1; }
}

done_already() { [ -s "$OUT/avg/model.bpk" ] && grep -q ' done: ' "$OUT/stage.txt" 2>/dev/null; }

case "${1:-}" in
build) setup_build build; exit 0 ;;
cache)
  if [ -f "$TMP/pid" ] && kill -0 "$(cat "$TMP/pid")" 2>/dev/null; then echo "run E is running on this machine; cache runs on a CPU runtime"; exit 1; fi
  setup_build cache; probe; reference; lists; PKEY=$(pkey); C=$CACHE/feats-$PKEY
  if cached; then stage "features cached ($PKEY); $FLUSH"; exit 0; fi
  rm -f "$C/pro.ok" "$C/dev.ok"
  room 7 cache
  mkdir -p "$TMP/dl" "$TMP/feats-pro" "$TMP/feats-dev"
  stage "cache: 16 professional and 2 dev shards ($PKEY)"
  xargs -P 4 -L 1 bash -c 'pro_shard "$@"' _ < "$TMP/pro.txt" || true
  while read -r p b; do f=$TMP/dl/$(basename "$p"); fetch "deepdml/tlog-clean-sf16k/resolve/main/$p" "$f" "$b" && prep "$TMP/feats-dev" "$f" --text-col label --reciter-col path; rm -f "$f"; done < "$TMP/dev.txt"
  [ "$(count "$TMP/feats-pro")" = 16 ] && [ "$(count "$TMP/feats-dev")" = 2 ] ||
    { stage "STOP: $(count "$TMP/feats-pro") of 16 professional, $(count "$TMP/feats-dev") of 2 dev shards (see $FETCH)"; cp "$FETCH" "$CACHE/fetch-e.log"; exit 1; }
  sed -i 's/"reciter":"tlog"/"reciter":"tlogdev"/g' "$TMP"/feats-dev/*.json
  # A canary on this CPU runtime: one phone shard thinned by pyarrow must prep, before any GPU time goes to all 73.
  K=$TMP/canary; rm -rf "${K:?}" && mkdir -p "$K/dl" "$K/thin" "$K/feats-tlog"
  read -r p b < "$TMP/tlog.txt"; (TMP=$K; tlog_shard "$p" "$b")
  [ "$(count "$K/feats-tlog")" = 1 ] || { stage "STOP: the thinned phone shard $p did not prep (see $FETCH)"; cp "$FETCH" "$CACHE/fetch-e.log"; exit 1; }
  stage "canary: $(grep 'rows, kept' "$FETCH" | tail -n 1 | cut -d' ' -f2-) -> $(python3 -c "import json, sys; print(len(json.load(open(sys.argv[1]))))" "$K"/feats-tlog/*.json) clips"
  for d in pro dev; do
    rm -rf "${C:?}/$d" && mkdir -p "$C/$d" && cp "$TMP/feats-$d"/* "$C/$d/"
    [ "$(count "$C/$d") $(bytes "$C/$d")" = "$(count "$TMP/feats-$d") $(bytes "$TMP/feats-$d")" ] || { stage "STOP: the copy of $d to Drive differs"; exit 1; }
    echo "$(count "$C/$d") $(bytes "$C/$d")" > "$C/$d.ok"
  done
  stage "features cached ($PKEY): pro $(cat "$C/pro.ok"), dev $(cat "$C/dev.ok"); $FLUSH"
  exit 0 ;;
status)
  set +e  # a missing log (still preparing) must not end the report early
  tail -n 6 "$OUT/stage.txt" 2>/dev/null; tail -n 3 "$OUT/log.txt" 2>/dev/null
  grep "eval step" "$OUT/log.txt" 2>/dev/null | grep -v onsets | tail -n 3
  grep "mid-stream onsets" "$OUT/log.txt" 2>/dev/null | tail -n 1 | cut -c1-200
  echo "--- stdout.txt:"; tail -n 3 "$OUT/stdout.txt" 2>/dev/null
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null || echo "no GPU"
  [ -f "$TMP/pid" ] && kill -0 "$(cat "$TMP/pid")" 2>/dev/null && echo "running (pid $(cat "$TMP/pid"))" || echo "not running"
  exit 0 ;;
follow)
  pid=$(cat "$TMP/pid" 2>/dev/null || true)
  [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null || { echo "not running"; tail -n 4 "$OUT/stage.txt" 2>/dev/null; echo "--- stdout.txt:"; tail -n 4 "$OUT/stdout.txt" 2>/dev/null; exit 0; }
  tail -n 4 -F --pid="$pid" "$OUT/stdout.txt" "$OUT/train.out" 2>/dev/null | grep --line-buffered -vE '^(batch [0-9]+:|ref: |hyp: )' || true
  exit 0 ;;
start)
  if [ -f "$TMP/pid" ] && kill -0 "$(cat "$TMP/pid")" 2>/dev/null; then echo "already running (pid $(cat "$TMP/pid"))"; exit 0; fi
  if done_already; then echo "run E is done: $OUT/avg/model.bpk"; tail -n 3 "$OUT/stage.txt"; exit 0; fi
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "no GPU: Runtime > Change runtime type > T4 GPU"; exit 1; }
  init_md5; setup_build start; probe; reference; lists; PKEY=$(pkey); C=$CACHE/feats-$PKEY
  cached || { rm -f "$C/pro.ok" "$C/dev.ok"; echo "the cached features for $PKEY are missing or incomplete on Drive: run 'bash $0 cache' on a CPU runtime"; exit 1; }
  room 3 start
  guard; checkpoint
  echo "$PKEY" > "$TMP/pkey"   # work uses start's lists and key
  nohup bash "$0" work >> "$OUT/stdout.txt" 2>&1 &
  echo $! > "$TMP/pid"; echo "started (pid $!); progress: bash $0 follow, or bash $0 status"; exit 0 ;;
work) ;;
*) echo "usage: $0 build|cache|start|follow|status"; exit 1 ;;
esac

LOG=$OUT/stage.txt
set -E
trap 'stage "STOP: line $LINENO failed: ${BASH_COMMAND%%$'\''\n'\''*} (see stdout.txt)"' ERR
[ -s "$TMP/pkey" ] && [ -x "$QV" ] || { stage "STOP: work is started by 'bash $0 start'"; exit 1; }
init_md5; PKEY=$(cat "$TMP/pkey"); C=$CACHE/feats-$PKEY
guard; checkpoint
mkdir -p "$TMP/dl" "$TMP/thin" "$TMP/feats-pro" "$TMP/feats-tlog" "$TMP/feats-dev" "$TMP/feats-fast" "$TMP/init"
cp "$UP"/init/* "$TMP/init/"
FEATS="$TMP/feats-pro,$TMP/feats-pro,$TMP/feats-tlog,$TMP/feats-dev"

# Professional and dev features: copied from Drive (never read over the mount), checked against the cache's counts.
restore() {  # <dirs...>
  local d
  for d in "$@"; do
    [ "$(count "$TMP/feats-$d") $(bytes "$TMP/feats-$d")" = "$(cat "$C/$d.ok")" ] || cp "$C/$d"/* "$TMP/feats-$d/"
    [ "$(count "$TMP/feats-$d") $(bytes "$TMP/feats-$d")" = "$(cat "$C/$d.ok")" ] || { stage "STOP: $d features differ from the cache's .ok"; return 1; }
  done
}

if [ "$FROM" -lt "$STEPS" ]; then
  avail=$(df --output=avail -BG /content 2>/dev/null | tail -n 1 | tr -dc 0-9 || true)
  [ "${avail:-0}" -ge 40 ] || { stage "STOP: $avail GB free on /content, the features need about 40"; exit 1; }
  restore pro dev & RESTORE=$!
  # The phone shards, all 73 (a resume preps them again: the VM's disk is gone), then every miss twice more.
  stage "phone features: 73 shards at every 2nd row"
  xargs -P 4 -L 1 bash -c 'tlog_shard "$@"' _ < "$TMP/tlog.txt" || true
  for pass in 1 2; do
    while read -r p b; do [ -s "$TMP/feats-tlog/$(basename "$p" .parquet).json" ] || echo "$p $b"; done < "$TMP/tlog.txt" > "$TMP/missing.txt"
    [ -s "$TMP/missing.txt" ] || break
    stage "refetch $pass: $(wc -l < "$TMP/missing.txt") phone shards"
    xargs -P 2 -L 1 bash -c 'tlog_shard "$@"' _ < "$TMP/missing.txt" || true
  done
  [ ! -f "$FETCH" ] || cp "$FETCH" "$OUT/fetch.log"
  N=$(count "$TMP/feats-tlog")
  stage "tlog $N of 73 ($(du -sh "$TMP/feats-tlog" | cut -f1)); downloads in $OUT/fetch.log"
  [ "$N" = 73 ] || { stage "STOP: $N of 73 phone shards; run again (see fetch.log)"; exit 1; }
  wait $RESTORE
else
  restore dev   # the run is trained: only its averaging and scoring are left
fi

# The fast dev set: the dev clips of ordinary pace (3-8 units/s) played $RATE times faster, as training's tempo
# augmentation makes them (data.rs `tempo`: log-mel frames interpolated at j * rate).
python3 - "$TMP/feats-dev" "$TMP/feats-fast" $RATE <<'PY'
import glob, json, os, sys
import numpy as np
src, out, rate = sys.argv[1], sys.argv[2], float(sys.argv[3])
for f in sorted(glob.glob(os.path.join(src, '*.json'))):
    idx = json.load(open(f)); mm = np.memmap(f[:-5] + '.f16', dtype='<f2', mode='r')
    stem = os.path.join(out, os.path.basename(f)[:-5]); keep, off = [], 0
    with open(stem + '.f16', 'wb') as w:
        for u in idx:
            n = u['frames']
            if n == 0 or not 3.0 <= len(u['units']) / (n * 0.01) <= 8.0:
                continue
            x = np.asarray(mm[u['offset'] * 80:(u['offset'] + n) * 80], dtype=np.float32).reshape(n, 80)
            m = int(np.floor(n / rate)); p = np.arange(m, dtype=np.float32) * np.float32(rate)
            i = np.minimum(p.astype(np.int64), n - 1); k = np.minimum(i + 1, n - 1); a = (p - i)[:, None]
            w.write((x[i] * (1 - a) + x[k] * a).astype('<f2').tobytes())
            keep.append(dict(u, offset=off, frames=m)); off += m
    json.dump(keep, open(stem + '.json', 'w'))
PY

dev_score() {  # <model.bpk> [feats dir] -> "PER head" on the dev shards (or the fast dev set); nothing if scoring failed
  rm -rf "$TMP/score" && mkdir -p "$TMP/score" && cp "$TMP/init/config.json" "$TMP/init/norm.json" "$TMP/score/" || return 1
  (cd "$SRC" && "$QV" train --device cuda --run "$TMP/score" --feats "${2:-$TMP/feats-dev}" --valid-reciters none --init "$1" \
    --level-match --score-out "$TMP/score/dev.tsv" >/dev/null 2>&1) || return 1
  python3 -c '
import sys
e = n = k = h = 0
for l in open(sys.argv[1]):
    r = l.rstrip("\n").split("\t"); err, u = int(r[8]), max(int(r[6]), 1); e += err; n += u; k += 1; h += err / u <= 0.30
print("%.2f %.1f" % (100 * e / max(n, 1), 100 * h / max(k, 1)))' "$TMP/score/dev.tsv" || return 1; }
onset() {  # <run dir with model.bpk> -> Khaalid's first units deleted after the 0.8 s pause and the insertions per onset
  local line
  line=$(cd "$SRC" && "$QV" train --device cuda --run "$1" --init "$1/model.bpk" --feats "$FEATS" --onset-only $FLAGS 2>/dev/null | grep 'mid-stream onsets') || return 1
  python3 -c "
import re, sys
d = re.search(r'0\.8 s pause[^|]*?khaalid ([\d.]+)% of', sys.argv[1])
i = re.search(r'insertions per onset/first units substituted: 0\.8 s pause ([\d.]+)/', sys.argv[1])
d and print(d.group(1), i.group(1) if i else '?')" "$line" || return 1; }
mean() {  # <out dir> <checkpoints...>: their average, as a run directory
  mkdir -p "$1" && cp "$OUT/config.json" "$OUT/norm.json" "$1/" && "$QV" average --run "$OUT" --out "$1/model.bpk" "${@:2}" >/dev/null; }

cp "$TMP/init/config.json" "$TMP/init/norm.json" "$OUT/"
[ -s "$OUT/base.txt" ] || dev_score "$TMP/init/model.bpk" > "$OUT/base.txt" || { rm -f "$OUT/base.txt"; stage "STOP: scoring davg on dev failed"; exit 1; }
[ -s "$OUT/base-fast.txt" ] || dev_score "$TMP/init/model.bpk" "$TMP/feats-fast" > "$OUT/base-fast.txt" || { rm -f "$OUT/base-fast.txt"; stage "STOP: scoring davg on fast dev failed"; exit 1; }
read -r base_per base_head < "$OUT/base.txt"
read -r fast_per fast_head < "$OUT/base-fast.txt"
stage "base on dev 50+68: PER $base_per%, head $base_head%; at ${RATE}x: PER $fast_per%, head $fast_head%"

if [ "$FROM" -lt "$STEPS" ]; then
  # The pace filter (run D's, Fable): phone clips whose length per unit is implausible are cut or mislabelled. Letter-only
  # openings are a long madd per letter (2:1 has a median of 0.69 s per unit) and get 0.10-1.5 s.
  python3 - "$TMP/feats-tlog" > "$TMP/pace.tsv" <<'PY'
import glob, json, os, sys
LETTERS = {(s, 1) for s in (2, 3, 7, 19, 20, 26, 28, 29, 30, 31, 32, 36, 40, 41, 42, 43, 44, 45, 46)} | {(42, 2)}
for f in sorted(glob.glob(os.path.join(sys.argv[1], '*.json'))):
    stem = os.path.basename(f)[:-5]
    for i, u in enumerate(json.load(open(f))):
        n = max(len(u['units']), 1)
        hi = 1.5 if (u['surah'], u['ayah_from']) in LETTERS and u['ayah_to'] == u['ayah_from'] else 0.35
        if not 0.10 <= u['frames'] * 0.01 / n <= hi:
            print(f"{stem}\t{i}\ttlog\t{u['surah']}\t{u['ayah_from']}\t{u['frames']}\t{n}\t99\t0")
PY
  stage "pace filter drops $(wc -l < "$TMP/pace.tsv") phone clips"

  # What the run trains on, shard by shard and the clips the pace filter drops: written at the first start, the same at
  # every resume or no resume.
  { (cd "$TMP" && for d in feats-pro feats-tlog feats-dev; do for j in "$d"/*.json; do echo "$j $(stat -c %s "$j") $(stat -c %s "${j%.json}.f16")"; done; done)
    echo "pace.tsv $(sha256sum < "$TMP/pace.tsv" | cut -c1-64)"; } > "$TMP/manifest.txt"
  if [ "$FROM" = 0 ]; then
    cp "$TMP/manifest.txt" "$OUT/manifest.txt"
  elif ! cmp -s "$TMP/manifest.txt" "$OUT/manifest.txt"; then
    { diff "$OUT/manifest.txt" "$TMP/manifest.txt" || true; } | head -n 5 >> "$OUT/stage.txt"; stage "STOP: the features differ from the first start's (manifest.txt); not resuming"; exit 1
  fi

  START="--init $TMP/init/model.bpk"; [ "$FROM" = 0 ] || START=--resume
  stage "training ($START at step $FROM of $STEPS, at most $HOURS h)"
  lines=0; [ ! -s "$OUT/log.txt" ] || lines=$(wc -l < "$OUT/log.txt")
  (cd "$SRC" && exec "$QV" train --device cuda --run "$OUT" $START --feats "$FEATS" --scores "$TMP/pace.tsv" --max-hours "$HOURS" $FLAGS) >> "$OUT/train.out" 2>&1 &
  TRAIN=$!
  echo $TRAIN > "$TMP/train.pid"
  alive() { kill -0 $TRAIN 2>/dev/null; }

  # The pace of this session: s/step 100 steps in (step 100 of a first start), and when the run would end.
  ( trap - ERR; set +e
    until [ "$(tail -n +$(( lines + 1 )) "$OUT/log.txt" 2>/dev/null | grep -c '^step ')" -ge 4 ] || ! alive; do sleep 30; done
    l=$(tail -n +$(( lines + 1 )) "$OUT/log.txt" 2>/dev/null | grep '^step ' | sed -n 4p)
    [ -n "$l" ] || exit 0
    read -r at sps < <(echo "$l" | sed -E 's/^step ([0-9]+) .*\| ([0-9.]+) s\/step.*/\1 \2/')
    stage "step $at: $sps s/step; $STEPS steps would end in $(python3 -c "print(round(($STEPS - $at) * $sps / 3600, 2))") h plus evaluations" ) &

  # Breakage guards on the dev shards (the real gates are local); a stop leaves runs/e/stopped, which refuses a resume.
  # A guard that cannot score says so and is tried again by the next session.
  #   step 900: PER within base + 6
  #   step 2100, the mean of 1500/1800/2100: head at least base - 4, PER within base + 3, Khaalid's first units after a
  #             0.8 s pause deleted at most 12%; insertions per onset and the 1.5x head are staged, not gated
  halt() { echo "$*" > "$OUT/stopped"; stage "GATE: $*: stopping"; kill $TRAIN; }
  ( trap 'stage "GATE: line $LINENO failed: ${BASH_COMMAND%%$'\''\n'\''*} (see stdout.txt); not gated"; exit 0' ERR
    until [ -s "$OUT/ckpt-900.bpk" ] || [ -s "$OUT/gate-900.txt" ] || ! alive; do sleep 60; done
    if [ -s "$OUT/ckpt-900.bpk" ] && [ ! -s "$OUT/gate-900.txt" ]; then
      s=$(dev_score "$OUT/ckpt-900.bpk" || true)
      if [ -z "$s" ]; then
        stage "GATE 900: scoring failed (see stdout.txt); not gated"
      else
        read -r per head <<< "$s"
        echo "$per $head" > "$OUT/gate-900.txt"
        stage "step 900: dev PER $per%, head $head% (base $base_per% / $base_head%)"
        if python3 -c "import sys; sys.exit(0 if $per > $base_per + 6 else 1)"; then halt "dev PER $per% at step 900 (base $base_per% + 6)"; exit 0; fi
      fi
    fi
    until [ -s "$OUT/ckpt-2100.bpk" ] || [ -s "$OUT/gate-2100.txt" ] || ! alive; do sleep 60; done
    if [ -s "$OUT/ckpt-2100.bpk" ] && [ ! -s "$OUT/gate-2100.txt" ]; then
      mean "$TMP/gate" "$OUT/ckpt-1500.bpk" "$OUT/ckpt-1800.bpk" "$OUT/ckpt-2100.bpk" || { stage "GATE 2100: averaging failed; not gated"; exit 0; }
      s=$(dev_score "$TMP/gate/model.bpk" || true); f=$(dev_score "$TMP/gate/model.bpk" "$TMP/feats-fast" || true); o=$(onset "$TMP/gate" || true)
      [ -n "$s" ] && [ -n "$o" ] || { stage "GATE 2100: scoring or onsets failed (see stdout.txt); not gated"; exit 0; }
      read -r per head <<< "$s"; read -r onsets ins <<< "$o"; read -r fper fhead <<< "${f:-? ?}"
      echo "$per $head $fper $fhead $onsets $ins" > "$OUT/gate-2100.txt"
      stage "gate at step 2100 (mean of 3): dev PER $per%, head $head% (base $base_per% / $base_head%); at ${RATE}x head $fhead% (base $fast_head%); Khaalid onsets $onsets%, insertions per onset $ins"
      if python3 -c "import sys; sys.exit(0 if $head < $base_head - 4 or $per > $base_per + 3 or $onsets > 12 else 1)"; then
        halt "head $head% (base $base_head% - 4), PER $per% (base $base_per% + 3) or onsets $onsets% (12%) at step 2100"
      fi
    fi ) &

  wait $TRAIN && rc=0 || rc=$?
  at=$(cat "$OUT/step" 2>/dev/null || echo 0)
  if [ -s "$OUT/stopped" ]; then stage "training stopped at step $at by a gate"; exit 0; fi
  if [ "$rc" != 0 ]; then
    stage "STOP: qv train exited $rc at step $at (this session started at $FROM); the end of train.out:"
    tail -n 3 "$OUT/train.out" | tee -a "$OUT/stage.txt"
    [ "$at" -gt "$FROM" ] && stage "it saved step $at first: 'bash $0 start' resumes from there" || stage "it saved no step: read train.out before starting again (a failure at the start repeats)"
    exit 1
  fi
  stage "training stopped at step $at"
  if [ "$at" != "$STEPS" ]; then stage "stopped at $at of $STEPS: run 'bash $0 start' again to resume"; exit 0; fi
fi

# The model: the mean of the last four checkpoints (lr 6.3e-5 down to 6e-6).
for s in 2700 3000 3300 3600; do [ -s "$OUT/ckpt-$s.bpk" ] || { stage "STOP: ckpt-$s.bpk is missing from runs/e; no average"; exit 1; }; done
mean "$OUT/avg" "$OUT"/ckpt-2700.bpk "$OUT"/ckpt-3000.bpk "$OUT"/ckpt-3300.bpk "$OUT"/ckpt-3600.bpk
s=$(dev_score "$OUT/avg/model.bpk" || true); f=$(dev_score "$OUT/avg/model.bpk" "$TMP/feats-fast" || true)
read -r per head <<< "${s:-? ?}"; read -r fper fhead <<< "${f:-? ?}"
stage "averaged 2700-3600: dev PER $per%, head $head% (base $base_per% / $base_head%); at ${RATE}x: PER $fper%, head $fhead% (base $fast_per% / $fast_head%)"
{ grep "mid-stream onsets" "$OUT/log.txt" | tail -n 1 | tee -a "$OUT/stage.txt"; } || true
stage "done: $OUT/avg/model.bpk (amateur, guard and user benches run locally); $FLUSH"
