#!/usr/bin/env bash
# Live-pipeline recall of the checker on errbench clips (edited and clean), via `qv listen --fast`.
cd "$(dirname "$0")/.."
D=${1:-data/bench/errclips}
python3 -I - "$D" "${RUN:-runs/v3}" <<'PY'
import json, subprocess, sys, collections
d, run = sys.argv[1], sys.argv[2]
m = json.load(open(f"{d}/manifest.json"))
hits = collections.Counter(); total = collections.Counter()
for e in m:
    out = subprocess.run(["./target/release/qv", "listen", "--run", run, "--file", f"{d}/{e['file']}", "--fast", "--port", "8794"],
                         capture_output=True, text=True, env={"RAYON_NUM_THREADS": "4", "PATH": "/usr/bin"}).stdout
    s, a, w = map(int, e["word"].split(":"))
    found = []
    for line in out.splitlines():
        if '"findings"' in line:
            for f in json.loads(line)["findings"]:
                fs, fa, fw = map(int, f["loc"].split(":"))
                found.append((fs, fa, fw, f["kind"]))
    total[e["kind"]] += 1
    if e["kind"] == "clean":
        hits["clean"] += len(found)
    elif any((fs, fa) == (s, a) and abs(fw - w) <= 1 for fs, fa, fw, _ in found):
        hits[e["kind"]] += 1
for k in ("omitted", "substituted"):
    print(f"live recall {k}: {hits[k]}/{total[k]} = {100*hits[k]/max(total[k],1):.1f}%")
print(f"clean clips: {hits['clean']} findings on {total['clean']} clean ayahs")
PY
