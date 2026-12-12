# Label audit of the clean training shards with one of our clean models (`qv label-audit`), on the CPU: part PART of N
# of the shards whose path contains ONLY ("" = every shard). MODEL is the model folder in qwesdme/qv-clean-model.
# Builds qv (no microphone) from qv-clean-audit-src, then audits every shard i with i % N == PART, two at a time.
import glob, os, subprocess, time, concurrent.futures as cf
PART, N, MODEL, ONLY = @PART@, @N@, "@MODEL@", "@ONLY@"
T0 = time.time()
def log(m): print(f"{time.strftime('%H:%M:%S')} +{time.time()-T0:.0f}s {m}", flush=True)
tars = glob.glob("/kaggle/input/**/qv-main-src.tar.gz", recursive=True)
dirs = [os.path.dirname(os.path.dirname(os.path.dirname(p))) for p in glob.glob("/kaggle/input/**/crates/qv/Cargo.toml", recursive=True)]
ref = glob.glob("/kaggle/input/**/qv-clean-audit-src2/**/ref-clean.json", recursive=True) or glob.glob("/kaggle/input/**/ref-clean.json", recursive=True)
ref = ref[0]
model = os.path.dirname(glob.glob(f"/kaggle/input/**/{MODEL}/model.bpk", recursive=True)[0])
os.makedirs("/tmp/q", exist_ok=True)
if tars and os.path.isfile(tars[0]): subprocess.run(["tar", "-xzf", tars[0], "-C", "/tmp/q"], check=True)
else: subprocess.run(f"cp -r {dirs[0]}/. /tmp/q/", shell=True, check=True)
log(f"source from {tars or dirs}")
env = dict(os.environ, CARGO_HOME="/tmp/cargo", RUSTUP_HOME="/tmp/rustup", PATH="/tmp/cargo/bin:" + os.environ["PATH"], CARGO_PROFILE_RELEASE_DEBUG="0")
subprocess.run("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal > /dev/null 2>&1", shell=True, check=True, env=env)
log("rustup done")
r = subprocess.run(["cargo", "build", "--release", "-p", "qv", "--no-default-features"], cwd="/tmp/q", env=env, capture_output=True, text=True)
if r.returncode: print(r.stderr[-3000:]); raise SystemExit("build failed")
log("built")
qv = "/tmp/q/target/release/qv"
shards = sorted({p[:-5] for p in glob.glob("/kaggle/input/**/feats/feats-*/**/*.json", recursive=True) if os.path.exists(p[:-5] + ".f16") and ONLY in p})
mine = shards[PART::N]
log(f"{len(shards)} shards in all, {len(mine)} here; model {model}; ref {ref}")
out = "/kaggle/working/audit"; os.makedirs(out, exist_ok=True)
def one(i_s):
    i, s = i_s
    d = f"/tmp/sh/{i}"; os.makedirs(d, exist_ok=True)
    name = os.path.basename(s)
    for ext in (".f16", ".json"):
        if not os.path.exists(f"{d}/{name}{ext}"): os.symlink(s + ext, f"{d}/{name}{ext}")
    folder = s.split("/feats/")[1].rsplit("/", 1)[0]
    o = f"{out}/{folder.replace('/', '_')}__{name}.tsv"
    if os.path.exists(o): return
    t = time.time()
    r = subprocess.run([qv, "label-audit", "--feats", d, "--run", model, "--reference", ref, "--out", o + ".part"], capture_output=True, text=True)
    if r.returncode: log(f"FAIL {s}: {r.stderr[-400:]}"); return
    os.rename(o + ".part", o)
    n = sum(1 for _ in open(o))
    log(f"{folder}/{name}: {n} utterances in {time.time()-t:.0f} s")
with cf.ThreadPoolExecutor(2) as ex:
    list(ex.map(one, enumerate(mine)))
log("end")
