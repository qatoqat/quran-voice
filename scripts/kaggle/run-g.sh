#!/usr/bin/env bash
# Run G as one Kaggle background session on "GPU T4 x2": two arms of run F's flow (docs/DESIGN.md §38) at once, one
# per T4, each fine-tuning run F's averaged model (runs/kaggle-f/runs/f/avg, md5 c86731cd) for 3000 steps at lr 1e-4
# after a 100-step warmup, annealed by step, on run F's data with run F's flags but for:
#   G-A, GPU 0, seed 7: --chunks 4,4,8 --lefts 8,16, two thirds of the steps at 160 ms, for the listener's switch to
#        160 ms chunks;
#   G-B, GPU 1, seed 8: --chunks 4,8 --lefts 8,16 as run F, and --mic-noise 0.5,10,20 for 0.5,5,20: runs E and F each
#        lost about 0.8 pt on the amateur bench, and noise down to a 5 dB contrast is a suspect.
# The shared part runs once: the CUDA binary (key-checked as in run F), the reference from quran.com into /tmp, run
# F's features (16 professional shards, all 73 phone shards at every 2nd row, dev 50 and 68, the pace filter), and run
# F's average scored on dev at 8/8, at 1.5x and at 4/16 with the onset metric at both: every arm's base. Then the arms
# train side by side, each with RAYON_NUM_THREADS=2 (the session has 4 CPUs), run F's guards at steps 900 and 2100,
# and run F's model, the mean of checkpoints 2100-3000, scored as run F's was. A guard's stop or a failure ends one arm
# only; when both are over, runs/g-summary.txt puts each arm's average beside run F's, both scored on this session.
# Time (a session stops at 12 h): run F spent 38 min before training, 17 of them building (this source's key is not
# run F's: built again), and 1.5 h on its 3000 steps at 1.65-1.73 s/step with evaluations. Two arms share the CPUs,
# where the batches and the CTC are made: perhaps 2-2.8 s/step, 1.8-2.5 h, about 2.7-3.4 h in all (each arm stages its
# pace at step 100). Each trainer gets --max-hours 10.5 less the time spent (about 9.8), is killed half an hour after
# that, and no scoring runs past the 11.5th hour: a slow arm is cut, averaged from its checkpoints from 2100 on, and
# scored before 12 h.
# Inputs, a private dataset: quran-voice-src.tar.gz (which Kaggle unpacks into quran-voice-src/), this script, run F's
# averaged model as f-model.bpk, f-config.json and f-norm.json, and optionally the CUDA binary as qv-cuda-<key> with
# its sha256 in qv-cuda-<key>.ok; without it the binary is built here. The reference comes from the public quran.com API
# at run time and stays in /tmp: nothing from quran.com is in the dataset or the output (the trainer's sample `ref:`
# lines are taken out of each arm's log.txt and train.out).
# Bundle (local, nothing uploaded by it): scripts/colab/bundle.sh <dataset dir> runs/kaggle-f/runs/f/avg
# scripts/kaggle/run-g.sh . and, in the folder, model.bpk, config.json and norm.json renamed with an f- prefix and a
# dataset-metadata.json ({"title": "quran-voice-run-g", "id": "<user>/quran-voice-run-g", "licenses": [{"name":
# "other"}]}). The kernel folder: `sed "s/run\.sh/run-g.sh/; s/run B/run G/" scripts/kaggle/kernel.py` as kernel.py,
# and run F's kernel-metadata.json with "id": "<user>/qv-run-g", "dataset_sources": ["<user>/quran-voice-run-g"] and
# "machine_shape": "NvidiaTeslaT4" (GPU T4 x2; GPU and internet on, private).
# Outputs, kept as the kernel's (private) output: /kaggle/working/runs/g-a and runs/g-b, each with run F's files
# (run.json, stage.txt, stdout.txt, train.out, log.txt, fetch.log, manifest.txt, base*.txt, ckpt-*/optim-*,
# gate-*.txt, pause-*.txt, chunk4.txt, onsets-*.txt, avg/model.bpk) and avg.txt, the shared part's stage and stdout
# lines in both; runs/g-summary.txt. Exit status 1 when the shared part stops, else 0 (an arm's end is in its files).
# Usage in the kernel: bash run-g.sh /kaggle/input/<dataset>. Here: DRY=1 bash scripts/kaggle/run-g.sh <dataset dir>
# prints each command as it would run (+ lines) in a temporary folder, with stand-ins for the GPU, Hugging Face and
# qv that write at once what the script reads: the script's own logic runs end to end in seconds.
set -euo pipefail
IN=${1:?input dataset dir}
T0=$(date +%s)
DRY=${DRY:-0}
if [ "$DRY" = 1 ]; then D=$(mktemp -d); WORK=${WORK:-$D/working/runs}; TMP=${TMP:-$D/qv}; POLL=1; X=say; else POLL=60; X=; fi
WORK=${WORK:-/kaggle/working/runs}
TMP=${TMP:-/tmp/qv}; SRC=$TMP/src; QV=$SRC/target/release/qv
STEPS=3000
RATE=1.5   # the fast dev set: the dev clips at this tempo
HARD=$(( T0 + 41400 ))   # 11.5 h: no trainer or scoring runs past it
export RUSTFLAGS="-C target-cpu=x86-64-v3"   # part of the binary's key, as on Colab
export HF_AUTH=${HF_TOKEN:+Authorization: Bearer $HF_TOKEN}
# Run F's flags with run G's rate, warmup and left contexts; the seed, chunks and mic noise are the arm's.
# 29 Nov 2026: --context/--concat/--gap/--gap-long dropped (they spliced a second clip into an item: a cut previous ayah,
# joins under 1 s, two tlog users); the run this script made used them (models.toml has its recipe).
SHARED="--valid-reciters tlogdev,khaalid_abdullaah_al-qahtaanee,muhammad_jibreel --max-unit-loss 4.5
  --lr 1e-4 --warmup 100 --steps $STEPS --max-frames 32000 --eval-every 300 --keep-ckpts --onset-items 1000
  --stream-only --lefts 8,16 --level-match --room-aug 0.5 --noise-snr 0,30 --mumble 0.15 --vtlp-inband
  --tempo 0.8,2.0 --tempo-keep 0.3 --tempo-keep-words 5
  --edge-pause 0.5,300 --breath 0.5 --pause-blank 1.0,4"
A_FLAGS="--seed 7 --chunks 4,4,8 --mic-noise 0.5,5,20 $SHARED"
B_FLAGS="--seed 8 --chunks 4,8 --mic-noise 0.5,10,20 $SHARED"
for a in g-a g-b; do
  [ ! -e "$WORK/$a/step" ] || { echo "$WORK/$a already holds a run at step $(cat "$WORK/$a/step"): this script starts one, it does not resume"; exit 1; }
done
mkdir -p "$WORK/g-a" "$WORK/g-b" "$TMP/dl" "$TMP/thin" "$TMP/feats-pro" "$TMP/feats-tlog" "$TMP/feats-dev" "$TMP/feats-fast" "$TMP/init" "$TMP/base"
exec 3>&1 > >(tee -a "$WORK/g-a/stdout.txt" "$WORK/g-b/stdout.txt") 2>&1   # fd 3: the kernel's log alone
FETCH=$TMP/fetch.log
stage() { echo "$(date +%H:%M:%S) $*" | tee -a "$WORK/g-a/stage.txt" "$WORK/g-b/stage.txt"; }
say() { local l; printf -v l ' %q' "$@"; echo "+$l" >&3; }   # DRY=1: a command as it would run
# runs/g-summary.txt, written when the script ends, whatever ended it: each arm's average and run F's, both scored
# here, and run F's own session's numbers in brackets.
summary() {
  python3 - "$WORK" "$T0" <<'PY' | tee "$WORK/g-summary.txt"
import os, re, sys, time
work, t0 = sys.argv[1], float(sys.argv[2])
def text(arm, name):
    try:
        with open(os.path.join(work, arm, name)) as f: return f.read().strip()
    except OSError: return ''
def two(arm, name, i=0): return (text(arm, name).split()[i:i + 2] + ['-', '-'])[:2]
arms = ['g-a', 'g-b']
b = next((a for a in arms if text(a, 'base.txt')), 'g-a')
own = {'8/8': ('60.58', '29.3'), '4/16': ('60.60', '27.9'), '1.5x': ('52.12', '33.9'), 'on8': ('5.4', '3.22'), 'on4': ('6.7', '3.07')}
here = {'8/8': two(b, 'base.txt'), '4/16': two(b, 'base-4.txt'), '1.5x': two(b, 'base-fast.txt'), 'on8': two(b, 'base-onsets.txt'), 'on4': two(b, 'base-onsets.txt', 2)}
got = {a: {'8/8': two(a, 'avg.txt'), '1.5x': two(a, 'avg.txt', 2), '4/16': two(a, 'chunk4.txt'), 'on8': two(a, 'chunk4.txt', 4), 'on4': two(a, 'chunk4.txt', 6)} for a in arms}
def flag(arm, k):
    m = re.search(k + r' (\S+)', text(arm, 'run.json')); return m.group(1) if m else '?'
print(f"run G, {time.strftime('%d %b %H:%M', time.gmtime(t0))} UTC, {(time.time() - t0) / 3600:.1f} h: the arms' averages and run F's, scored here [run F's session]")
print(f"{'':26}{'G-A':16}{'G-B':16}{'run F avg':16}[run F]")
for k, name in [('8/8', 'dev PER, head 8/8'), ('4/16', 'dev PER, head 4/16'), ('1.5x', 'dev PER, head 1.5x'), ('on8', 'onsets %, ins 8/8'), ('on4', 'onsets %, ins 4/16')]:
    print(f"{name:26}" + ''.join(f"{' '.join(v[k]):16}" for v in (got['g-a'], got['g-b'], {k: here[k]})) + f"[{' '.join(own[k])}]")
print("pause stats (P(non-blank) > 0.5 / before a clip / mean P / items), on each arm's 200 unseen batches:")
def pause(arm, which):
    t = text(arm, f'pause-{which}.txt')
    if not t: return '-'
    g = lambda p: (m.group(1) if (m := re.search(p, t)) else '?')
    return ' / '.join(g(p) + '%' for p in (r'on ([\d.]+)% of \d+ blank', r'before a clip ([\d.]+)%', r'mean P\(non-blank\) ([\d.]+)%', r'in ([\d.]+)% of the \d+ items'))
for a in arms:
    print(f"  {a.upper()}: {pause(a, 'avg')}; run F's average on the same: {pause(a, 'base')}")
print("  [run F's session, its own batches: 0.09% / 0.16% / 0.70% / 3.7%]")
for a in arms:
    lines = text(a, 'stage.txt').splitlines()
    last = max((i for i, l in enumerate(lines) if re.match(r'\d\d:\d\d:\d\d ', l)), default=None)
    end = ' | '.join([lines[last][9:]] + lines[last + 1:]) if last is not None else 'not started'
    end = 'stopped by a gate: ' + text(a, 'stopped') if text(a, 'stopped') else end
    print(f"{a.upper()} (seed {flag(a, '--seed')}, chunks {flag(a, '--chunks')}, mic noise {flag(a, '--mic-noise')}): {end}")
PY
}
set -E
trap 'stage "STOP: line $LINENO failed: ${BASH_COMMAND%%$'\''\n'\''*} (see stdout.txt)"' ERR
trap 'summary || true' EXIT
export TMP QV FETCH SRC DRY

gpus() {
  if [ "$DRY" = 1 ]; then say nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; printf 'Tesla T4, 15360 MiB\n%.0s' 1 2
  else nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; fi
}
gpu=$(gpus 2>&1) && [ -n "$gpu" ] || { stage "STOP: no GPU (nvidia-smi: ${gpu:0:200})"; exit 1; }
n=$(grep -c . <<< "$gpu")
[ "$n" -ge 2 ] || { stage "STOP: $n GPU (${gpu//$'\n'/; }): run G trains one arm per GPU of a T4 x2"; exit 1; }
avail=$(df --output=avail -BG "$TMP" | tail -n 1 | tr -dc 0-9)
[ "${avail:-0}" -ge 45 ] || [ "$DRY" = 1 ] || { stage "STOP: $avail GB free in $TMP, the features need about 40"; exit 1; }
stage "run G on ${gpu//$'\n'/ + }, $(nproc) CPUs, $avail GB free in $TMP"
[ "$DRY" != 1 ] || stage "dry run in $D: stand-ins for the GPU, Hugging Face and qv"
for f in f-model.bpk f-config.json f-norm.json; do [ -s "$IN/$f" ] || { stage "STOP: no $f (run F's averaged model) in $IN"; exit 1; }; done
INIT_MD5=$(md5sum "$IN/f-model.bpk" | cut -c1-32)
case $INIT_MD5 in c86731cd*) ;; *) stage "STOP: $IN/f-model.bpk is not run F's average (md5 $INIT_MD5, want c86731cd...)"; exit 1 ;; esac
cp "$IN/f-model.bpk" "$TMP/init/model.bpk"; cp "$IN/f-config.json" "$TMP/init/config.json"; cp "$IN/f-norm.json" "$TMP/init/norm.json"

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
elif [ "$DRY" = 1 ]; then why="a dry run does not run qv-cuda-$KEY"
else
  cp "$bin" "$QV" && chmod +x "$QV"
  if [ "$(sha256sum < "$QV" | cut -c1-64)" != "$(cat "$bin.ok")" ]; then why="qv-cuda-$KEY does not match its .ok"
  elif ! err=$("$QV" --help 2>&1 >/dev/null); then why="qv-cuda-$KEY does not run here: ${err:0:200}"; fi
fi
qv_stub() {  # <path>: DRY=1's qv: says how it was called and writes at once what the script reads
  cat > "$1" <<'STUB'
#!/usr/bin/env bash
{ echo "+ ${CUDA_VISIBLE_DEVICES:+CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES RAYON_NUM_THREADS=$RAYON_NUM_THREADS }qv $*" >&3; } 2>/dev/null || echo "+ qv $*" >&2
opt() { local k=$1; shift; while [ $# -gt 0 ]; do [ "$1" != "$k" ] || { echo "${2:-}"; return; }; shift; done; }
e=$(( 50 + ${CUDA_VISIBLE_DEVICES:-9} ))   # errors per 100 units: run F's average 59 (scored before the arms), the arms 50, 51
case ${1:-} in
ref) mkdir -p data && echo '{}' > data/ref.json ;;
prep) s=$(opt --out-dir "$@")/$(basename "${@: -1}" .parquet); head -c 160 /dev/zero > "$s.f16"; echo '[]' > "$s.json" ;;
average) head -c 64 /dev/urandom > "$(opt --out "$@")" ;;
train)
  run=$(opt --run "$@")
  if [ -n "$(opt --score-out "$@")" ]; then printf 'dev\t0\ttlogdev\t1\t1\t500\t100\t1.0\t%d\n' "$e" > "$(opt --score-out "$@")"
  elif [[ " $* " == *" --onset-only "* ]]; then echo "mid-stream onsets (streaming $(opt --eval-chunk "$@")), first units deleted: 0.8 s pause 25.0% of 1000, del:ins 1.40 (khaalid $((e - 45)).0% of 149) | insertions per onset/first units substituted: 0.8 s pause 3.$e/21.0% (khaalid 4.10/14.0%)"
  elif [ -n "$(opt --pause-stats "$@")" ]; then echo "pause stats, dry run | P(non-blank) > 0.5 on 0.$e% of 189928 blank frames (the last 0.48 s before a clip 0.$((e + 10))% of 37728), mean P(non-blank) 0.70%, in 3.$e% of the 3313 items with blank frames"
  else for ((s = 100; s <= $(opt --steps "$@"); s += 100)); do   # training: a step line every 100 steps, a checkpoint every 300
    echo "step $s loss 1.800 pause 0.10% lr 1.00e-4 | 1.65 s/step, 150x realtime" >> "$run/log.txt"
    ((s % 300)) || { printf 'eval step %d PER(streaming 640ms) 33.00%%\nref: a b\nhyp: a b\n' "$s" >> "$run/log.txt"; echo x > "$run/ckpt-$s.bpk"; echo "$s" > "$run/step"; sleep 0.3; }
  done; fi ;;
esac
STUB
  chmod +x "$1"
}
BUILT=0
build() {  # <why>: the CUDA binary from the source, as on Colab (cudarc takes this machine's CUDA version)
  stage "binary: $1; building it (CUDA, $RUSTFLAGS)"
  rm -f "$QV"
  export CARGO_HOME=$TMP/cargo RUSTUP_HOME=$TMP/rustup PATH=$TMP/cargo/bin:$PATH
  [ -x "$TMP/cargo/bin/cargo" ] || $X curl -sSf https://sh.rustup.rs | $X sh -s -- -y --profile minimal >/dev/null
  (cd "$SRC" && CARGO_PROFILE_RELEASE_DEBUG=0 $X cargo build --release -p qv --no-default-features --features cuda 2>&1 | tail -n 3)
  [ "$DRY" != 1 ] || qv_stub "$QV"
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

# "path bytes" of every parquet file under <dataset>/<dir>.
hf_list() {
  curl_hf "https://huggingface.co/api/datasets/$1/tree/main/$2" | python3 -c "
import json, sys
for x in json.load(sys.stdin):
    if x['path'].endswith('.parquet'): print(x['path'], x.get('lfs', {}).get('size', x['size']))"
}
# One download, logged with its HTTP code, bytes and speed; a failure or a short file is logged and removed.
fetch() {  # <dataset path> <file> <bytes>
  local w rc got
  w=$(curl_hf -o "$2" -w '%{http_code} %{size_download} %{speed_download}' "https://huggingface.co/datasets/$1") && rc=0 || rc=$?
  got=$(stat -c %s "$2" 2>/dev/null || echo 0)
  if [ "$rc" = 0 ] && [ "$got" = "$3" ]; then echo "$(date +%T) ok $1 $w" >> "$FETCH"; return 0; fi
  echo "$(date +%T) FAILED $1: curl $rc, ${w:-no reply}, $got of $3 bytes" >> "$FETCH"; rm -f "$2"; return 1
}
thin() {  # <parquet> <out>: every 2nd row (pyarrow; global row parity)
  python3 -c "
import sys, pyarrow as pa, pyarrow.parquet as pq
src = pq.ParquetFile(sys.argv[1]); w = pq.ParquetWriter(sys.argv[2], src.schema_arrow); seen = kept = 0
for b in src.iter_batches(batch_size=256):
    keep = [i for i in range(b.num_rows) if (seen + i) % 2 == 0]; seen += b.num_rows; kept += len(keep)
    if keep: w.write_table(pa.Table.from_batches([b.take(pa.array(keep))]))
w.close(); print(sys.argv[1], seen, 'rows, kept', kept)" "$1" "$2"
}
if [ "$DRY" = 1 ]; then   # Hugging Face's listings in run F's shape; downloads and thinning only say themselves
  hf_list() {
    say curl_hf "https://huggingface.co/api/datasets/$1/tree/main/$2"
    case $1 in
    */everyayah) for i in $(seq 0 131); do printf 'data/train-%05d-of-00132.parquet 1000\n' "$i"; done; echo 'data/test-00000-of-00001.parquet 1000' ;;
    *) for i in $(seq 0 78); do printf 'data/clean-%05d.parquet 1000\n' "$i"; done ;;
    esac
  }
  fetch() { say curl_hf -o "$2" "https://huggingface.co/datasets/$1"; : > "$2"; echo "$(date +%T) ok $1 (dry run)" >> "$FETCH"; }
  thin() { say thin "$1" "$2"; cp "$1" "$2"; }
fi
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
# A phone shard at every 2nd row, prepped two at a time while four download.
tlog_shard() {  # <path> <bytes>
  local name f t; name=$(basename "$1"); f=$TMP/dl/$name; t=$TMP/thin/$name
  [ -s "$TMP/feats-tlog/${name%.parquet}.json" ] && return 0
  fetch "deepdml/tlog-clean-sf16k/resolve/main/$1" "$f" "$2" || return 0
  thin "$f" "$t" >> "$FETCH" 2>&1 || { echo "$(date +%T) FAILED thinning $name" >> "$FETCH"; rm -f "$f" "$t"; return 0; }
  rm -f "$f"
  flock "$TMP/prep.$(( 10#${name//[!0-9]/} % 2 )).lock" bash -c 'prep "$TMP/feats-tlog" "$1" --text-col label --reciter-col path' _ "$t"
  rm -f "$t"
}
export -f say curl_hf fetch thin prep pro_shard dev_shard tlog_shard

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

count() { find "$1" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l || true; }
# Every shard of <list> into <dir> by <function>, <parallel> downloads at a time, then every miss twice more.
get() {  # <list> <dir> <function> <parallel> <what>
  local pass n want a
  xargs -P "$4" -L 1 bash -c "$3"' "$@"' _ < "$1" || true
  for pass in 1 2; do
    while read -r p b; do [ -s "$2/$(basename "$p" .parquet).json" ] || echo "$p $b"; done < "$1" > "$TMP/missing.txt"
    [ -s "$TMP/missing.txt" ] || break
    stage "refetch $pass: $(wc -l < "$TMP/missing.txt") $5 shards"
    xargs -P 2 -L 1 bash -c "$3"' "$@"' _ < "$TMP/missing.txt" || true
  done
  [ ! -f "$FETCH" ] || for a in g-a g-b; do cp "$FETCH" "$WORK/$a/fetch.log"; done
  n=$(count "$2"); want=$(wc -l < "$1")
  stage "$5: $n of $want shards ($(du -sh "$2" | cut -f1)); $(df -h --output=avail "$TMP" | tail -n 1 | tr -d ' ') free; downloads in fetch.log"
  [ "$n" = "$want" ] || { stage "STOP: $n of $want $5 shards (see fetch.log)"; exit 1; }
}

# The dev shards first: run F's average scored on them is the CUDA binary's first test, before the bulk downloads.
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
q() {  # qv with a time limit: 20 min, or what is left of the session's 11.5 h
  local s=$(( HARD - $(date +%s) ))
  [ "$s" -le 1200 ] || s=1200
  [ "$s" -gt 0 ] || { echo "past the session's 11.5 h, not run: qv $*" >&2; return 124; }
  timeout "$s" "$QV" "$@"
}
dev_score() {  # <model.bpk> [feats dir] [chunk,left] -> "PER head" on the dev shards (or the fast dev set), streaming 8/8
  # unless asked; nothing if scoring failed (in $SCR, the arm's own folder)
  rm -rf "$SCR/score" && mkdir -p "$SCR/score" && cp "$TMP/init/config.json" "$TMP/init/norm.json" "$SCR/score/" || return 1
  (cd "$SRC" && q train --device cuda --run "$SCR/score" --feats "${2:-$TMP/feats-dev}" --valid-reciters none --init "$1" \
    --level-match --score-out "$SCR/score/dev.tsv" --eval-chunk "${3:-8,8}" > "$SCR/score.out" 2>&1) || return 1
  python3 -c '
import sys
e = n = k = h = 0
for l in open(sys.argv[1]):
    r = l.rstrip("\n").split("\t"); err, u = int(r[8]), max(int(r[6]), 1); e += err; n += u; k += 1; h += err / u <= 0.30
print("%.2f %.1f" % (100 * e / max(n, 1), 100 * h / max(k, 1)))' "$SCR/score/dev.tsv" || return 1; }
onset() {  # <run dir with model.bpk> [chunk,left] -> Khaalid's first units deleted after the 0.8 s pause and the insertions
  # per onset, streaming 8/8 unless asked (the whole line in <run dir>/onsets-<chunk,left>.txt)
  local line
  line=$(cd "$SRC" && q train --device cuda --run "$1" --init "$1/model.bpk" --feats "$FEATS" --onset-only $FLAGS --eval-chunk "${2:-8,8}" 2>/dev/null | grep 'mid-stream onsets') || return 1
  echo "$line" > "$1/onsets-${2:-8,8}.txt"
  python3 -c "
import re, sys
d = re.search(r'0\.8 s pause[^|]*?khaalid ([\d.]+)% of', sys.argv[1])
i = re.search(r'insertions per onset/first units substituted: 0\.8 s pause ([\d.]+)/', sys.argv[1])
d and print(d.group(1), i.group(1) if i else '?')" "$line" || return 1; }

# Run F's average on dev, every arm's base: the binary's first GPU use (a prebuilt binary that fails there is built
# again here, its CUDA bindings being the build machine's, and tried once more), then at 1.5x and at 4/16, and the
# onset metric at 8/8 and 4/16 (it reads no flag the arms set differently).
SCR=$TMP/base; FLAGS=$A_FLAGS
base() {
  dev_score "$TMP/init/model.bpk" > "$SCR/base.txt" && return 0
  rm -f "$SCR/base.txt"; stage "scoring run F's average on dev failed; the end of its output:"
  grep -vE '^(ref|hyp): ' "$SCR/score.out" | tail -n 5 | tee -a "$WORK/g-a/stage.txt" "$WORK/g-b/stage.txt"; return 1
}
base || { [ "$BUILT" = 0 ] && build "the prebuilt one does not score on this GPU" && base; } || { stage "STOP: no binary that runs on this GPU"; exit 1; }
dev_score "$TMP/init/model.bpk" "$TMP/feats-fast" > "$SCR/base-fast.txt" || { rm -f "$SCR/base-fast.txt"; stage "STOP: scoring run F's average on fast dev failed"; exit 1; }
dev_score "$TMP/init/model.bpk" "" 4,16 > "$SCR/base-4.txt" || echo "? ?" > "$SCR/base-4.txt"
mkdir -p "$SCR/run" && cp "$TMP/init/model.bpk" "$TMP/init/config.json" "$TMP/init/norm.json" "$SCR/run/"
o8=$(onset "$SCR/run" || true); o4=$(onset "$SCR/run" 4,16 || true)
echo "${o8:-? ?} ${o4:-? ?}" > "$SCR/base-onsets.txt"
read -r base_per base_head < "$SCR/base.txt"
read -r fast_per fast_head < "$SCR/base-fast.txt"
read -r b4_per b4_head < "$SCR/base-4.txt"
read -r bon8 bin8 bon4 bin4 < "$SCR/base-onsets.txt"
stage "run F's average on dev 50+68: PER $base_per%, head $base_head%; at ${RATE}x: PER $fast_per%, head $fast_head%; at 4/16: PER $b4_per%, head $b4_head%; Khaalid onsets $bon8% / $bon4%, insertions per onset $bin8 / $bin4 (8/8 / 4/16)"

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
# What the runs train on, shard by shard, and the clips the pace filter drops.
{ (cd "$TMP" && for d in feats-pro feats-tlog feats-dev; do for j in "$d"/*.json; do echo "$j $(stat -c %s "$j") $(stat -c %s "${j%.json}.f16")"; done; done)
  echo "pace.tsv $(sha256sum < "$TMP/pace.tsv" | cut -c1-64)"; } > "$TMP/manifest.txt"
for a in g-a g-b; do cp "$TMP/manifest.txt" "$SCR"/base*.txt "$TMP/init/config.json" "$TMP/init/norm.json" "$WORK/$a/"; done

mean() {  # <out dir> <checkpoints...>: their average, as a run directory
  mkdir -p "$1" && cp "$OUT/config.json" "$OUT/norm.json" "$1/" && q average --run "$OUT" --out "$1/model.bpk" "${@:2}" >/dev/null; }
# The pause statistic (`--pause-stats`) on 200 batches the arm never trains on: P(non-blank) > 0.5 on the frames
# asked to be blank, streaming 8/8.
pause_stats() {  # <model.bpk> <out file>
  rm -rf "$SCR/pstats" && mkdir -p "$SCR/pstats" && cp "$TMP/init/config.json" "$TMP/init/norm.json" "$SCR/pstats/" || return 1
  (cd "$SRC" && q train --device cuda --run "$SCR/pstats" --init "$1" --feats "$FEATS" --scores "$TMP/pace.tsv" $FLAGS \
    --pause-stats "$STEPS,200" 2>/dev/null | grep '^pause stats' > "$2") && [ -s "$2" ]
}

# One arm: run F's training, guards, average and scores on GPU <gpu>, in $WORK/<name>, apart from the other arm.
arm() {  # <name> <gpu> <flags>
  NAME=$1; OUT=$WORK/$1; SCR=$TMP/$1; FLAGS=$3; LOG=$WORK/$1/stage.txt
  export CUDA_VISIBLE_DEVICES=$2 RAYON_NUM_THREADS=2
  exec > >(tee -a "$OUT/stdout.txt" >&3) 2>&1
  stage() { local t; t=$(date +%H:%M:%S); echo "$t $*" >> "$LOG"; echo "$t $NAME $*"; }
  trap 'stage "STOP: line $LINENO failed: ${BASH_COMMAND%%$'\''\n'\''*} (see stdout.txt)"' ERR
  # On the way out: no trainer left running, the kernel's log follower done, and the trainer's sample `ref:` lines
  # (quran.com's text as units) out of its logs.
  trap '[ -z "${TRAIN:-}" ] || kill "$TRAIN" 2>/dev/null; [ -z "${FOLLOW:-}" ] || wait "$FOLLOW" 2>/dev/null
    sed -i "/^ref: /d" "$OUT/log.txt" "$OUT/train.out" 2>/dev/null || true' EXIT
  mkdir -p "$SCR"
  local seed=${FLAGS#--seed }; seed=${seed%% *}
  printf '{"arm": "%s", "gpu": %d, "init_md5": "%s", "steps": %d, "seed": %d, "pkey": "%s", "max_hours": %s, "flags": "%s"}\n' \
    "$NAME" "$2" "$INIT_MD5" "$STEPS" "$seed" "$PKEY" "$HOURS" "$(echo $FLAGS)" > "$OUT/run.json"
  stage "training on GPU $2 (--init run F's average, $STEPS steps, seed $seed, at most $HOURS h)"
  (cd "$SRC" && exec timeout "$KILL" "$QV" train --device cuda --run "$OUT" --init "$TMP/init/model.bpk" --feats "$FEATS" --scores "$TMP/pace.tsv" --max-hours "$HOURS" $FLAGS) >> "$OUT/train.out" 2>&1 &
  TRAIN=$!
  alive() { kill -0 $TRAIN 2>/dev/null; }
  # The kernel's log follows log.txt without the sample transcripts, each line ending with the arm's name.
  ( tail -n +1 -F --pid=$TRAIN "$OUT/log.txt" 2>/dev/null | grep --line-buffered -vE '^(batch [0-9]+:|ref: |hyp: )' | sed -u "s/\$/ [$NAME]/" >&3 || true ) &
  FOLLOW=$!

  # The pace of this arm: s/step at step 100, and when it would end.
  ( trap - ERR; set +e
    until [ "$(cat "$OUT/log.txt" 2>/dev/null | grep -c '^step ')" -ge 4 ] || ! alive; do sleep $(( (POLL + 1) / 2 )); done
    l=$(grep '^step ' "$OUT/log.txt" 2>/dev/null | sed -n 4p)
    [ -n "$l" ] || exit 0
    read -r at sps < <(echo "$l" | sed -E 's/^step ([0-9]+) .*\| ([0-9.]+) s\/step.*/\1 \2/')
    stage "step $at: $sps s/step; $STEPS steps would end in $(python3 -c "print(round(($STEPS - $at) * $sps / 3600, 2))") h plus evaluations" ) &

  # Breakage guards on the dev shards (the real gates are local); a stop leaves runs/<name>/stopped.
  #   step 900: PER within base + 6
  #   step 2100, the mean of 1500/1800/2100: head at least base - 4, PER within base + 3, Khaalid's first units after a
  #             0.8 s pause deleted at most 12%; insertions per onset and the 1.5x head are staged, not gated
  halt() { echo "$*" > "$OUT/stopped"; stage "GATE: $*: stopping"; kill $TRAIN 2>/dev/null || true; }
  ( trap 'stage "GATE: line $LINENO failed: ${BASH_COMMAND%%$'\''\n'\''*} (see stdout.txt); not gated"; exit 0' ERR
    until [ -s "$OUT/ckpt-900.bpk" ] || ! alive; do sleep "$POLL"; done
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
    until [ -s "$OUT/ckpt-2100.bpk" ] || ! alive; do sleep "$POLL"; done
    if [ -s "$OUT/ckpt-2100.bpk" ]; then
      mean "$SCR/gate" "$OUT/ckpt-1500.bpk" "$OUT/ckpt-1800.bpk" "$OUT/ckpt-2100.bpk" || { stage "GATE 2100: averaging failed; not gated"; exit 0; }
      s=$(dev_score "$SCR/gate/model.bpk" || true); f=$(dev_score "$SCR/gate/model.bpk" "$TMP/feats-fast" || true); o=$(onset "$SCR/gate" || true)
      [ -n "$s" ] && [ -n "$o" ] || { stage "GATE 2100: scoring or onsets failed (see stdout.txt); not gated"; exit 0; }
      read -r per head <<< "$s"; read -r onsets ins <<< "$o"; read -r fper fhead <<< "${f:-? ?}"
      echo "$per $head $fper $fhead $onsets $ins" > "$OUT/gate-2100.txt"
      stage "gate at step 2100 (mean of 3): dev PER $per%, head $head% (base $base_per% / $base_head%); at ${RATE}x head $fhead% (base $fast_head%); Khaalid onsets $onsets%, insertions per onset $ins"
      if python3 -c "import sys; sys.exit(0 if $head < $base_head - 4 or $per > $base_per + 3 or $onsets > 12 else 1)"; then
        halt "head $head% (base $base_head% - 4), PER $per% (base $base_per% + 3) or onsets $onsets% (12%) at step 2100"
      fi
    fi ) &
  GATE=$!

  wait $TRAIN && rc=0 || rc=$?
  TRAIN=; wait $GATE || true
  at=$(cat "$OUT/step" 2>/dev/null || echo 0)
  if [ -s "$OUT/stopped" ]; then stage "training stopped at step $at by a gate"; exit 0; fi
  if [ "$rc" = 124 ]; then stage "the trainer outlasted its $HOURS h by half an hour: killed, its last checkpoint at step $at"
  elif [ "$rc" != 0 ]; then
    stage "STOP: qv train exited $rc at step $at; the end of train.out:"
    tail -n 3 "$OUT/train.out" | tee -a "$LOG"
    exit 1
  else stage "training stopped at step $at$([ "$at" = "$STEPS" ] || echo " of $STEPS (the $HOURS h cap)")"; fi
  # The training log's pause statistic: the share of the frames asked to be blank where a unit was likelier.
  python3 -c "
import re, sys
p = [float(m.group(1)) for m in re.finditer(r'^step \d+ loss [\d.]+ pause ([\d.]+)%', open(sys.argv[1]).read(), re.M)]
p and print('training pause share: steps 1-100 %.2f%%, last 100 %.2f%%' % (sum(p[:4]) / len(p[:4]), sum(p[-4:]) / len(p[-4:])))" "$OUT/log.txt" | tee -a "$LOG" || true

  # The model: the mean of checkpoints 2100-3000 (lr 2.3e-5 down to 2e-6); an arm cut by time averages the ones it has
  # from 2100 on, if two.
  ck=()
  if [ "$at" = "$STEPS" ]; then
    for s in 2100 2400 2700 3000; do [ -s "$OUT/ckpt-$s.bpk" ] || { stage "STOP: ckpt-$s.bpk is missing from runs/$NAME; no average"; exit 1; }; ck+=("$s"); done
  else
    for s in $(find "$OUT" -maxdepth 1 -name 'ckpt-*.bpk' -size +0 | sed -E 's/.*ckpt-([0-9]+)\.bpk$/\1/' | sort -n); do [ "$s" -lt 2100 ] || ck+=("$s"); done
    [ "${#ck[@]}" -ge 2 ] || { stage "stopped at $at of $STEPS: under two checkpoints from step 2100 on, no average; the checkpoints are in runs/$NAME"; exit 0; }
  fi
  span="${ck[0]}-${ck[-1]}"; files=(); for s in "${ck[@]}"; do files+=("$OUT/ckpt-$s.bpk"); done
  mean "$OUT/avg" "${files[@]}"
  s=$(dev_score "$OUT/avg/model.bpk" || true); f=$(dev_score "$OUT/avg/model.bpk" "$TMP/feats-fast" || true)
  read -r per head <<< "${s:-? ?}"; read -r fper fhead <<< "${f:-? ?}"
  echo "$per $head $fper $fhead $span" > "$OUT/avg.txt"
  stage "averaged $span: dev PER $per%, head $head% (base $base_per% / $base_head%); at ${RATE}x: PER $fper%, head $fhead% (base $fast_per% / $fast_head%)"
  { grep "mid-stream onsets" "$OUT/log.txt" | tail -n 1 | tee -a "$LOG"; } || true

  # The pause statistic on batches 3000-3199 of this arm's seed and flags, for run F's average and this arm's.
  for m in base:"$TMP/init/model.bpk" avg:"$OUT/avg/model.bpk"; do
    pause_stats "${m#*:}" "$OUT/pause-${m%%:*}.txt" && stage "pause stats, ${m%%:*}: $(sed 's/.*| //' "$OUT/pause-${m%%:*}.txt")" ||
      { rm -f "$OUT/pause-${m%%:*}.txt"; stage "pause stats of ${m%%:*} failed (see stdout.txt)"; }
  done

  # 160 ms chunks (chunk 4, left 16: the same 2.56 s of left context as 8/8): dev PER and head and the onset metric of
  # the average at 4/16 against 8/8, beside run F's average at 4/16 (the shared part's).
  c=$(dev_score "$OUT/avg/model.bpk" "" 4,16 || true)
  o8=$(onset "$OUT/avg" || true); o4=$(onset "$OUT/avg" 4,16 || true); cp "$OUT"/avg/onsets-*.txt "$OUT/" 2>/dev/null || true
  read -r cper chead <<< "${c:-? ?}"; read -r on8 in8 <<< "${o8:-? ?}"; read -r on4 in4 <<< "${o4:-? ?}"
  echo "$cper $chead $b4_per $b4_head $on8 $in8 $on4 $in4" > "$OUT/chunk4.txt"
  stage "chunk 4 / left 16: dev PER $cper%, head $chead% (8/8 $per% / $head%; run F's average at 4/16 $b4_per% / $b4_head%); Khaalid onsets $on4%, insertions per onset $in4 (8/8 $on8%, $in8)"
  stage "done: runs/$NAME/avg/model.bpk, the mean of checkpoints $span (amateur, guard and user benches run locally)"
}

HOURS=${HOURS:-$(python3 -c "print(round(10.5 - ($(date +%s) - $T0) / 3600, 2))")}
KILL=$(python3 -c "print(max(1, int(min(($HOURS + 0.5) * 3600, $HARD - $(date +%s)))))")
stage "training both arms: g-a on GPU 0, g-b on GPU 1, RAYON_NUM_THREADS=2 each, at most $HOURS h each (killed after ${KILL} s)"
arm g-a 0 "$A_FLAGS" & PA=$!
arm g-b 1 "$B_FLAGS" & PB=$!
wait $PA && ra=0 || ra=$?
wait $PB && rb=0 || rb=$?
echo "$(date +%H:%M:%S) both arms are over (exit g-a $ra, g-b $rb); runs/g-summary.txt:"
