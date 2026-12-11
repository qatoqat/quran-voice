# Trains the clean model's arms on the GPUs: run-clean.sh in arms mode on the features of the prep sessions mounted here.
import glob, json, os, signal, subprocess, time
CAP_MIN, DEADLINE, ARMS, LIMIT = @CAP@, @DEADLINE@, "@ARMS@", "@LIMIT@"
EXTRA = json.loads('''@EXTRA@''')
# "@FIND:<glob under /kaggle/input>@" in an EXTRA value: the first match (e.g. a mounted model to start an arm from).
def find(v):
    import re
    def one(m):
        hits = sorted(glob.glob("/kaggle/input/**/" + m.group(1), recursive=True))
        assert hits, f"nothing matches {m.group(1)}"
        return hits[0]
    return re.sub(r"@FIND:([^@]+)@", one, v)
EXTRA = {k: find(v) for k, v in EXTRA.items()}
print("EXTRA", EXTRA)
run = min(glob.glob("/kaggle/input/**/run-clean.sh", recursive=True), key=lambda p: p.count("/"))
# Feature roots: a prep session's qv/feats, or a dataset's feats (e.g. qv-clean-zaib-feats, uploaded without qv/).
feats = sorted(p for p in glob.glob("/kaggle/input/**/feats", recursive=True)
               if os.path.isdir(p) and any(c.startswith("feats-") for c in os.listdir(p)))
print("features from", feats)
env = dict(os.environ, MODE="arms", MAXF="16000", DEADLINE=str(DEADLINE), ARMS=ARMS, LIMIT=LIMIT, FEATS=",".join(feats), **EXTRA)
steps = sorted(glob.glob("/kaggle/input/**/train-*/step", recursive=True))
if steps:
    env["RESUME"] = os.path.dirname(os.path.dirname(steps[0]))
    print("resume from", env["RESUME"])
p = subprocess.Popen(["bash", run, os.path.dirname(run)], env=env, start_new_session=True)
# Watchdog: every WATCH_S, print each arm's newest loss line to the kernel log (readable while the kernel runs), and
# stop an arm whose mean loss over its last 50 lines is still above PLATEAU after step PLATEAU_STEP: it sits on the
# CTC blank plateau (the 29 Nov cur/T2/T3 collapses) and would burn the rest of the session for nothing.
WATCH_S, PLATEAU, PLATEAU_STEP = int(EXTRA.get("WATCH_S", 600)), float(EXTRA.get("PLATEAU", 2.6)), int(EXTRA.get("PLATEAU_STEP", 9000))
def watch():
    stopped = set()
    while p.poll() is None:
        time.sleep(WATCH_S)
        for log in sorted(glob.glob("/kaggle/working/qv/train-*/log.txt")):
            arm = log.split("/")[-2][len("train-"):]
            try:
                rows = [l.split() for l in open(log) if l.startswith("step ") and " loss " in l]
            except OSError:
                continue
            if not rows:
                continue
            print(time.strftime("%H:%M:%S"), arm, " ".join(rows[-1][:8]), flush=True)
            step, recent = int(rows[-1][1]), [float(r[3]) for r in rows[-50:]]
            if arm not in stopped and step >= PLATEAU_STEP and sum(recent) / len(recent) > PLATEAU:
                stopped.add(arm)
                print(f"WATCHDOG: arm {arm} at step {step}: mean loss {sum(recent) / len(recent):.3f} > {PLATEAU}: blank plateau, stopping it", flush=True)
                subprocess.run(["pkill", "-TERM", "-f", f"qv/train-{arm} --device"])
import threading
threading.Thread(target=watch, daemon=True).start()
try:
    p.wait(timeout=CAP_MIN * 60)
except subprocess.TimeoutExpired:
    os.killpg(p.pid, signal.SIGTERM)
    time.sleep(30)
    os.killpg(p.pid, signal.SIGKILL)
print(open("/kaggle/working/qv/stage.txt").read())
