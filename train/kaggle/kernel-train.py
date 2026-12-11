# Trains the clean model's arms on the GPUs: run-clean.sh in arms mode on the features of the prep sessions mounted here.
import glob, json, os, signal, subprocess, time
CAP_MIN, DEADLINE, ARMS, LIMIT = @CAP@, @DEADLINE@, "@ARMS@", "@LIMIT@"
EXTRA = json.loads('''@EXTRA@''')
run = min(glob.glob("/kaggle/input/**/run-clean.sh", recursive=True), key=lambda p: p.count("/"))
feats = sorted(glob.glob("/kaggle/input/**/qv/feats", recursive=True))
print("features from", feats)
env = dict(os.environ, MODE="arms", MAXF="16000", DEADLINE=str(DEADLINE), ARMS=ARMS, LIMIT=LIMIT, FEATS=",".join(feats), **EXTRA)
steps = sorted(glob.glob("/kaggle/input/**/train-*/step", recursive=True))
if steps:
    env["RESUME"] = os.path.dirname(os.path.dirname(steps[0]))
    print("resume from", env["RESUME"])
p = subprocess.Popen(["bash", run, os.path.dirname(run)], env=env, start_new_session=True)
try:
    p.wait(timeout=CAP_MIN * 60)
except subprocess.TimeoutExpired:
    os.killpg(p.pid, signal.SIGTERM)
    time.sleep(30)
    os.killpg(p.pid, signal.SIGKILL)
print(open("/kaggle/working/qv/stage.txt").read())
