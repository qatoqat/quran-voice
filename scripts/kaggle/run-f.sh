#!/usr/bin/env bash
# Run F as one Kaggle background session on a T4 (docs/DESIGN.md §38): run E's flow, data and recipe with the pauses
# fixed. Run E's averaged model (runs/run-e-avg, md5 895f986e) fine-tuned for 3000 steps at seed 6, lr 1.5e-4 after a
# 200-step warmup, annealed by step, on the 16 professional shards, all 73 Tarteel phone shards at every 2nd row and the
# two dev shards: strict items' pauses asked to be blank (--pause-blank 1.0,4), 40% of the gaps 1.6-8 s long
# (--gap-long), post pauses of up to 3 s (--edge-pause 0.5,300), synthetic breaths in gaps and post pauses (--breath
# 0.5), and 160 ms chunks beside 320 ms ones (--chunks 4,8 --lefts 8,16), so the listener can later run at 160 ms.
# Gated at steps 900 and 2100 as run E was; the model is the mean of checkpoints 2100-3000, scored on dev at chunk 8
# (the gates' and today's runtime) and at chunk 4, with the pause statistic before and after.
# Inputs, a private dataset: quran-voice-src.tar.gz (which Kaggle unpacks into quran-voice-src/), this script, run E's
# averaged model as model.bpk, config.json and norm.json, and the CUDA binary as qv-cuda-<key> with its sha256 in
# qv-cuda-<key>.ok, built here from the source only when it is missing or does not run (the key is what the build reads:
# run E's binary does not fit this source). The reference comes from the public quran.com API at run time and stays
# in /tmp: nothing from quran.com is in the dataset or the output.
# Bundle (local, nothing uploaded by it): scripts/colab/bundle.sh data/kaggle/run-f/dataset runs/run-e-avg
# scripts/kaggle/run-f.sh . makes the dataset folder (source tarball without data/, runs/ or target/, the model at the
# root, this script); add its dataset-metadata.json ({"title": "quran-voice-run-f", "id": "<user>/quran-voice-run-f",
# "licenses": [{"name": "other"}]}) and, to skip the build here, qv-cuda-<key> and its .ok from `scripts/colab/run-e.sh
# build` on a CPU runtime with this bundle (same key). The kernel folder: `sed "s/run\.sh/run-f.sh/; s/run B/run F/"
# scripts/kaggle/kernel.py` as kernel.py, and run E's kernel-metadata.json with "id": "<user>/qv-run-f" and
# "dataset_sources": ["<user>/quran-voice-run-f"] (GPU and internet on, private).
# Outputs, kept as the kernel's output: /kaggle/working/runs/f (run.json, stage.txt, stdout.txt, train.out, log.txt,
# fetch.log, manifest.txt, base*.txt, ckpt-*/optim-*, gate-*.txt, pause-*.txt, chunk4.txt, onsets-*.txt, avg/model.bpk).
# Usage in the kernel: bash run-f.sh /kaggle/input/<dataset>
set -euo pipefail
IN=${1:?input dataset dir}
T0=$(date +%s)
OUT=${OUT:-/kaggle/working/runs/f}
TMP=${TMP:-/tmp/qv}; SRC=$TMP/src; QV=$SRC/target/release/qv
STEPS=3000; SEED=6
RATE=1.5   # the fast dev set: the dev clips at this tempo
export RUSTFLAGS="-C target-cpu=x86-64-v3"   # part of the binary's key, as on Colab
export HF_AUTH=${HF_TOKEN:+Authorization: Bearer $HF_TOKEN}
# 29 Nov 2026: --context/--concat/--gap/--gap-long dropped (they spliced a second clip into an item: a cut previous ayah,
# joins under 1 s, two tlog users); the run this script made used them (models.toml has its recipe).
FLAGS="--seed $SEED --valid-reciters tlogdev,khaalid_abdullaah_al-qahtaanee,muhammad_jibreel --max-unit-loss 4.5
  --lr 1.5e-4 --warmup 200 --steps $STEPS --max-frames 32000 --eval-every 300 --keep-ckpts --onset-items 1000
  --stream-only --chunks 4,8 --lefts 8,16 --level-match --room-aug 0.5 --noise-snr 0,30 --mumble 0.15 --vtlp-inband
  --mic-noise 0.5,5,20 --tempo 0.8,2.0 --tempo-keep 0.3 --tempo-keep-words 5
  --edge-pause 0.5,300 --breath 0.5 --pause-blank 1.0,4"
[ ! -e "$OUT/step" ] || { echo "$OUT already holds a run at step $(cat "$OUT/step"): this script starts one, it does not resume"; exit 1; }
mkdir -p "$OUT" "$TMP/dl" "$TMP/thin" "$TMP/feats-pro" "$TMP/feats-tlog" "$TMP/feats-dev" "$TMP/feats-fast" "$TMP/init"
exec 3>&1 > >(tee -a "$OUT/stdout.txt") 2>&1   # fd 3: the kernel's log alone
LOG=$OUT/stage.txt
FETCH=$TMP/fetch.log
stage() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }
set -E
trap 'stage "STOP: line $LINENO failed: ${BASH_COMMAND%%$'\''\n'\''*} (see stdout.txt)"' ERR
export TMP QV FETCH SRC

gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1) && [ -n "$gpu" ] || { stage "STOP: no GPU (nvidia-smi: ${gpu:0:200})"; exit 1; }
gpu=${gpu%%$'\n'*}   # the first of a T4 x2 (no head: under pipefail, a SIGPIPE to nvidia-smi read as no GPU)
avail=$(df --output=avail -BG "$TMP" | tail -n 1 | tr -dc 0-9)
[ "${avail:-0}" -ge 45 ] || { stage "STOP: $avail GB free in $TMP, the features need about 40"; exit 1; }
stage "run F on $gpu, $(nproc) CPUs, $avail GB free in $TMP"
for f in model.bpk config.json norm.json; do [ -s "$IN/$f" ] || { stage "STOP: no $f (run E's averaged model) in $IN"; exit 1; }; done
INIT_MD5=$(md5sum "$IN/model.bpk" | cut -c1-32)
case $INIT_MD5 in 895f986e*) ;; *) stage "STOP: $IN/model.bpk is not run E's average (md5 $INIT_MD5, want 895f986e...)"; exit 1 ;; esac
cp "$IN/model.bpk" "$IN/config.json" "$IN/norm.json" "$TMP/init/"

# The binary's key, as on Colab: what the build reads (Cargo files, crates, vendor, with a src.patch beside the tarball
# applied) and the target CPU.
rm -rf "$SRC" && mkdir -p "$SRC"
if [ -d "$IN/quran-voice-src" ]; then cp -r "$IN/quran-voice-src/." "$SRC/"   # Kaggle unpacks an uploaded tarball
else tar -xzf "$IN/quran-voice-src.tar.gz" -C "$SRC"; fi
[ ! -s "$IN/src.patch" ] || (cd "$SRC" && patch -p1 --forward --quiet < "$IN/src.patch")
KEY=$({ (cd "$SRC" && find Cargo.toml Cargo.lock crates vendor -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum); echo "$RUSTFLAGS"; } | sha256sum | cut -c1-12)
bin=$IN/qv-cuda-$KEY; why=
mkdir -p "$(dirname "$QV")"
if [ ! -s "$bin" ] || [ ! -s "$bin.ok" ]; then why="no qv-cuda-$KEY with its .ok in the dataset"
else
  cp "$bin" "$QV" && chmod +x "$QV"
  if [ "$(sha256sum < "$QV" | cut -c1-64)" != "$(cat "$bin.ok")" ]; then why="qv-cuda-$KEY does not match its .ok"
  elif ! err=$("$QV" --help 2>&1 >/dev/null); then why="qv-cuda-$KEY does not run here: ${err:0:200}"; fi
fi
BUILT=0
build() {  # <why>: the CUDA binary from the source, as on Colab (cudarc takes this machine's CUDA version)
  stage "binary: $1; building it (CUDA, $RUSTFLAGS)"
  rm -f "$QV"
  export CARGO_HOME=$TMP/cargo RUSTUP_HOME=$TMP/rustup PATH=$TMP/cargo/bin:$PATH
  [ -x "$TMP/cargo/bin/cargo" ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null
  (cd "$SRC" && CARGO_PROFILE_RELEASE_DEBUG=0 cargo build --release -p qv --no-default-features --features cuda 2>&1 | tail -n 3)
  [ -x "$QV" ] || { stage "STOP: the build made no binary"; exit 1; }
  BUILT=1; stage "built ($KEY)"
}
if [ -z "$why" ]; then stage "binary: the prebuilt one ($KEY)"; else build "$why"; fi

# data/ref.json from the public quran.com API, in /tmp only.
mkdir -p "$SRC/data"
for i in 1 2 3; do
  stage "reference from the quran.com API"
  (cd "$SRC" && "$QV" ref --from-api | tail -n 1) && [ -s "$SRC/data/ref.json" ] && break
  [ "$i" != 3 ] || { stage "STOP: no reference from the quran.com API"; exit 1; }
  sleep 60
done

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
hf_list tarteel-ai/everyayah data | grep '/train-' > "$TMP/pro-all.txt" || true
n=$(wc -l < "$TMP/pro-all.txt")
[ "$n" -ge 16 ] || { stage "STOP: the everyayah listing has $n shards"; exit 1; }
for i in $(seq 0 15); do sed -n "$(( 1 + i * (n / 16) ))p" "$TMP/pro-all.txt"; done > "$TMP/pro.txt"
hf_list deepdml/tlog-clean-sf16k data | grep -E '/clean-[0-9]{5}\.parquet ' > "$TMP/tlog-all.txt" || true
grep -vE '/clean-000(21|41|50|61|68|72)\.parquet ' "$TMP/tlog-all.txt" > "$TMP/tlog.txt" || true
grep -E '/clean-000(50|68)\.parquet ' "$TMP/tlog-all.txt" > "$TMP/dev.txt" || true
[ "$(wc -l < "$TMP/pro.txt")" = 16 ] && [ "$(wc -l < "$TMP/tlog.txt")" = 73 ] && [ "$(wc -l < "$TMP/dev.txt")" = 2 ] ||
  { stage "STOP: the datasets list $(wc -l < "$TMP/pro.txt") pro, $(wc -l < "$TMP/tlog.txt") phone, $(wc -l < "$TMP/dev.txt") dev shards (want 16, 73, 2)"; exit 1; }

# The features' key (Colab's cache key): what prep reads them with, the reference and the shard lists.
PKEY=$({ find "$SRC/crates/qv-audio/src" "$SRC/crates/qv-text/src" -type f | sort | xargs cat
  cat "$SRC/crates/qv/src/prep.rs" "$SRC/Cargo.lock" "$SRC/data/ref.json" "$TMP/pro.txt" "$TMP/dev.txt"; } | sha256sum | cut -c1-12)
printf '{"init_md5": "%s", "steps": %d, "seed": %d, "pkey": "%s", "flags": "%s"}\n' "$INIT_MD5" "$STEPS" "$SEED" "$PKEY" "$(echo $FLAGS)" > "$OUT/run.json"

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
dev_shard() {  # <path> <bytes>
  local f; f=$TMP/dl/$(basename "$1")
  [ -s "$TMP/feats-dev/$(basename "$1" .parquet).json" ] && return 0
  fetch "deepdml/tlog-clean-sf16k/resolve/main/$1" "$f" "$2" && prep "$TMP/feats-dev" "$f" --text-col label --reciter-col path; rm -f "$f"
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
export -f fetch prep pro_shard dev_shard tlog_shard

count() { find "$1" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l || true; }
# Every shard of <list> into <dir> by <function>, <parallel> downloads at a time, then every miss twice more.
get() {  # <list> <dir> <function> <parallel> <what>
  local pass n want
  xargs -P "$4" -L 1 bash -c "$3"' "$@"' _ < "$1" || true
  for pass in 1 2; do
    while read -r p b; do [ -s "$2/$(basename "$p" .parquet).json" ] || echo "$p $b"; done < "$1" > "$TMP/missing.txt"
    [ -s "$TMP/missing.txt" ] || break
    stage "refetch $pass: $(wc -l < "$TMP/missing.txt") $5 shards"
    xargs -P 2 -L 1 bash -c "$3"' "$@"' _ < "$TMP/missing.txt" || true
  done
  [ ! -f "$FETCH" ] || cp "$FETCH" "$OUT/fetch.log"
  n=$(count "$2"); want=$(wc -l < "$1")
  stage "$5: $n of $want shards ($(du -sh "$2" | cut -f1)); $(df -h --output=avail "$TMP" | tail -n 1 | tr -d ' ') free; downloads in fetch.log"
  [ "$n" = "$want" ] || { stage "STOP: $n of $want $5 shards (see fetch.log)"; exit 1; }
}

# The dev shards first: run E's average scored on them is the CUDA binary's first test, before the bulk downloads.
stage "dev features: 2 shards ($PKEY)"
get "$TMP/dev.txt" "$TMP/feats-dev" dev_shard 2 dev
sed -i 's/"reciter":"tlog"/"reciter":"tlogdev"/g' "$TMP"/feats-dev/*.json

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

FEATS="$TMP/feats-pro,$TMP/feats-pro,$TMP/feats-tlog,$TMP/feats-dev"
dev_score() {  # <model.bpk> [feats dir] [chunk,left] -> "PER head" on the dev shards (or the fast dev set), streaming 8/8
  # unless asked; nothing if scoring failed
  rm -rf "$TMP/score" && mkdir -p "$TMP/score" && cp "$TMP/init/config.json" "$TMP/init/norm.json" "$TMP/score/" || return 1
  (cd "$SRC" && "$QV" train --device cuda --run "$TMP/score" --feats "${2:-$TMP/feats-dev}" --valid-reciters none --init "$1" \
    --level-match --score-out "$TMP/score/dev.tsv" --eval-chunk "${3:-8,8}" > "$TMP/score.out" 2>&1) || return 1
  python3 -c '
import sys
e = n = k = h = 0
for l in open(sys.argv[1]):
    r = l.rstrip("\n").split("\t"); err, u = int(r[8]), max(int(r[6]), 1); e += err; n += u; k += 1; h += err / u <= 0.30
print("%.2f %.1f" % (100 * e / max(n, 1), 100 * h / max(k, 1)))' "$TMP/score/dev.tsv" || return 1; }
onset() {  # <run dir with model.bpk> [chunk,left] -> Khaalid's first units deleted after the 0.8 s pause and the insertions
  # per onset, streaming 8/8 unless asked (the whole line in <run dir>/onsets-<chunk,left>.txt)
  local line
  line=$(cd "$SRC" && "$QV" train --device cuda --run "$1" --init "$1/model.bpk" --feats "$FEATS" --onset-only $FLAGS --eval-chunk "${2:-8,8}" 2>/dev/null | grep 'mid-stream onsets') || return 1
  echo "$line" > "$1/onsets-${2:-8,8}.txt"
  python3 -c "
import re, sys
d = re.search(r'0\.8 s pause[^|]*?khaalid ([\d.]+)% of', sys.argv[1])
i = re.search(r'insertions per onset/first units substituted: 0\.8 s pause ([\d.]+)/', sys.argv[1])
d and print(d.group(1), i.group(1) if i else '?')" "$line" || return 1; }
mean() {  # <out dir> <checkpoints...>: their average, as a run directory
  mkdir -p "$1" && cp "$OUT/config.json" "$OUT/norm.json" "$1/" && "$QV" average --run "$OUT" --out "$1/model.bpk" "${@:2}" >/dev/null; }

cp "$TMP/init/config.json" "$TMP/init/norm.json" "$OUT/"
# Run E's average on dev is the binary's first GPU use: a prebuilt binary that fails there is built again here (its CUDA bindings
# are the build machine's) and tried once more.
base() {
  dev_score "$TMP/init/model.bpk" > "$OUT/base.txt" && return 0
  rm -f "$OUT/base.txt"; stage "scoring run E's average on dev failed; the end of its output:"
  grep -vE '^(ref|hyp): ' "$TMP/score.out" | tail -n 5 | tee -a "$LOG"; return 1
}
base || { [ "$BUILT" = 0 ] && build "the prebuilt one does not score on this GPU" && base; } || { stage "STOP: no binary that runs on this GPU"; exit 1; }
dev_score "$TMP/init/model.bpk" "$TMP/feats-fast" > "$OUT/base-fast.txt" || { rm -f "$OUT/base-fast.txt"; stage "STOP: scoring run E's average on fast dev failed"; exit 1; }
read -r base_per base_head < "$OUT/base.txt"
read -r fast_per fast_head < "$OUT/base-fast.txt"
stage "base on dev 50+68: PER $base_per%, head $base_head%; at ${RATE}x: PER $fast_per%, head $fast_head%"

stage "professional features: 16 shards"
get "$TMP/pro.txt" "$TMP/feats-pro" pro_shard 4 professional
stage "phone features: 73 shards at every 2nd row"
get "$TMP/tlog.txt" "$TMP/feats-tlog" tlog_shard 4 phone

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
# What the run trains on, shard by shard, and the clips the pace filter drops.
{ (cd "$TMP" && for d in feats-pro feats-tlog feats-dev; do for j in "$d"/*.json; do echo "$j $(stat -c %s "$j") $(stat -c %s "${j%.json}.f16")"; done; done)
  echo "pace.tsv $(sha256sum < "$TMP/pace.tsv" | cut -c1-64)"; } > "$OUT/manifest.txt"

# Training gets what the session leaves after 11 h, less what is spent so far (averaging and scoring follow).
HOURS=${HOURS:-$(python3 -c "print(round(11.0 - ($(date +%s) - $T0) / 3600, 2))")}
stage "training (--init run E's average, $STEPS steps, at most $HOURS h)"
(cd "$SRC" && exec "$QV" train --device cuda --run "$OUT" --init "$TMP/init/model.bpk" --feats "$FEATS" --scores "$TMP/pace.tsv" --max-hours "$HOURS" $FLAGS) >> "$OUT/train.out" 2>&1 &
TRAIN=$!
alive() { kill -0 $TRAIN 2>/dev/null; }
# The kernel's log follows log.txt without the sample transcripts.
( tail -n +1 -F --pid=$TRAIN "$OUT/log.txt" 2>/dev/null | grep --line-buffered -vE '^(batch [0-9]+:|ref: |hyp: )' >&3 || true ) &

# The pace of this session: s/step at step 100, and when the run would end.
( trap - ERR; set +e
  until [ "$(cat "$OUT/log.txt" 2>/dev/null | grep -c '^step ')" -ge 4 ] || ! alive; do sleep 30; done
  l=$(grep '^step ' "$OUT/log.txt" 2>/dev/null | sed -n 4p)
  [ -n "$l" ] || exit 0
  read -r at sps < <(echo "$l" | sed -E 's/^step ([0-9]+) .*\| ([0-9.]+) s\/step.*/\1 \2/')
  stage "step $at: $sps s/step; $STEPS steps would end in $(python3 -c "print(round(($STEPS - $at) * $sps / 3600, 2))") h plus evaluations" ) &

# Breakage guards on the dev shards (the real gates are local); a stop leaves runs/f/stopped.
#   step 900: PER within base + 6
#   step 2100, the mean of 1500/1800/2100: head at least base - 4, PER within base + 3, Khaalid's first units after a
#             0.8 s pause deleted at most 12%; insertions per onset and the 1.5x head are staged, not gated
halt() { echo "$*" > "$OUT/stopped"; stage "GATE: $*: stopping"; kill $TRAIN; }
( trap 'stage "GATE: line $LINENO failed: ${BASH_COMMAND%%$'\''\n'\''*} (see stdout.txt); not gated"; exit 0' ERR
  until [ -s "$OUT/ckpt-900.bpk" ] || ! alive; do sleep 60; done
  if [ -s "$OUT/ckpt-900.bpk" ]; then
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
  until [ -s "$OUT/ckpt-2100.bpk" ] || ! alive; do sleep 60; done
  if [ -s "$OUT/ckpt-2100.bpk" ]; then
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
  stage "STOP: qv train exited $rc at step $at; the end of train.out:"
  tail -n 3 "$OUT/train.out" | tee -a "$LOG"
  exit 1
fi
stage "training stopped at step $at"
[ "$at" = "$STEPS" ] || { stage "stopped at $at of $STEPS (the $HOURS h cap): no average; the checkpoints are in runs/f"; exit 0; }
# The training log's pause statistic: the share of the frames asked to be blank where a unit was likelier.
python3 -c "
import re, sys
p = [float(m.group(1)) for m in re.finditer(r'^step \d+ loss [\d.]+ pause ([\d.]+)%', open(sys.argv[1]).read(), re.M)]
p and print('training pause share: steps 1-100 %.2f%%, last 100 %.2f%%' % (sum(p[:4]) / len(p[:4]), sum(p[-4:]) / len(p[-4:])))" "$OUT/log.txt" | tee -a "$LOG" || true

# The model: the mean of the last four checkpoints (lr 3.7e-5 down to 3e-6).
for s in 2100 2400 2700 3000; do [ -s "$OUT/ckpt-$s.bpk" ] || { stage "STOP: ckpt-$s.bpk is missing from runs/f; no average"; exit 1; }; done
mean "$OUT/avg" "$OUT"/ckpt-2100.bpk "$OUT"/ckpt-2400.bpk "$OUT"/ckpt-2700.bpk "$OUT"/ckpt-3000.bpk
s=$(dev_score "$OUT/avg/model.bpk" || true); f=$(dev_score "$OUT/avg/model.bpk" "$TMP/feats-fast" || true)
read -r per head <<< "${s:-? ?}"; read -r fper fhead <<< "${f:-? ?}"
stage "averaged 2100-3000: dev PER $per%, head $head% (base $base_per% / $base_head%); at ${RATE}x: PER $fper%, head $fhead% (base $fast_per% / $fast_head%)"
{ grep "mid-stream onsets" "$OUT/log.txt" | tail -n 1 | tee -a "$LOG"; } || true

# The pause statistic (`--pause-stats`) on 200 batches the run never trained on, before and after: P(non-blank) > 0.5 on
# the frames run F asks to be blank, streaming 8/8.
pause_stats() {  # <model.bpk> <out file>
  rm -rf "$TMP/pstats" && mkdir -p "$TMP/pstats" && cp "$TMP/init/config.json" "$TMP/init/norm.json" "$TMP/pstats/" || return 1
  (cd "$SRC" && "$QV" train --device cuda --run "$TMP/pstats" --init "$1" --feats "$FEATS" --scores "$TMP/pace.tsv" $FLAGS \
    --pause-stats "$STEPS,200" 2>/dev/null | grep '^pause stats' > "$2") && [ -s "$2" ]
}
for m in base:"$TMP/init/model.bpk" avg:"$OUT/avg/model.bpk"; do
  pause_stats "${m#*:}" "$OUT/pause-${m%%:*}.txt" && stage "pause stats, ${m%%:*}: $(sed 's/.*| //' "$OUT/pause-${m%%:*}.txt")" ||
    { rm -f "$OUT/pause-${m%%:*}.txt"; stage "pause stats of ${m%%:*} failed (see stdout.txt)"; }
done

# 160 ms chunks (chunk 4, left 16: the same 2.56 s of left context as 8/8), for a runtime switch after training: dev PER
# and head and the onset metric of the average at 4/16 against 8/8, and run E's average, which never trained at 4, at 4/16.
c=$(dev_score "$OUT/avg/model.bpk" "" 4,16 || true); b=$(dev_score "$TMP/init/model.bpk" "" 4,16 || true)
o8=$(onset "$OUT/avg" || true); o4=$(onset "$OUT/avg" 4,16 || true); cp "$OUT"/avg/onsets-*.txt "$OUT/" 2>/dev/null || true
read -r cper chead <<< "${c:-? ?}"; read -r bper bhead <<< "${b:-? ?}"; read -r on8 in8 <<< "${o8:-? ?}"; read -r on4 in4 <<< "${o4:-? ?}"
echo "$cper $chead $bper $bhead $on8 $in8 $on4 $in4" > "$OUT/chunk4.txt"
stage "chunk 4 / left 16: dev PER $cper%, head $chead% (8/8 $per% / $head%; run E's average at 4/16 $bper% / $bhead%); Khaalid onsets $on4%, insertions per onset $in4 (8/8 $on8%, $in8)"
stage "done: runs/f/avg/model.bpk (amateur, guard and user benches run locally)"
