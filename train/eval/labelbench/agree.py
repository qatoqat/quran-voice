"""agree.py AUDIT_A AUDIT_B OUT: combine two judges' fix lists (label_classify rules). Keep when both keep; apply B's fix
when both fix to targets within max(2,10%) edits of each other; drop the clip on any disagreement. A clip only B judged follows B."""
import sys, subprocess, tempfile, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refunits import Ref, edit
R = Ref(); C = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "label_classify.py")
def fixes(audit):
    t = tempfile.mktemp(); subprocess.run(["python3", "-I", C, audit, "--fix", t], capture_output=True, check=True)
    d = {(r[0], r[1]): r for r in (l.rstrip("\n").split("\t") for l in open(t))}; os.remove(t); return d
def sp(x): s, ab = x.split(":"); a, b = ab.split("-"); return int(s), int(a), int(b)
def target(f): return R.span(*sp(f[4]))[int(f[5]):int(f[6])]
A, B = fixes(sys.argv[1]), fixes(sys.argv[2])
keys = {(l.split("\t")[0], l.split("\t")[1]): l.split("\t")[3] for l in open(sys.argv[2])}
ka = {(l.split("\t")[0], l.split("\t")[1]) for l in open(sys.argv[1])}
out = []; n = {"keep": 0, "fix": 0, "drop-disagree": 0, "drop-both": 0}
for k, lab in keys.items():
    a, b = A.get(k), B.get(k)
    if k not in ka:  # only B judged it: B alone decides
        if b: out.append(b); n["only-b"] = n.get("only-b", 0) + 1
        continue
    if a is None and b is None: n["keep"] += 1; continue
    if a and b and a[3] == "drop" and b[3] == "drop": out.append(b); n["drop-both"] += 1; continue
    if a and b and a[3] != "drop" and b[3] != "drop":
        ta, tb = target(a), target(b)
        if edit(ta, tb) <= max(2, 0.1 * max(len(ta), len(tb))): out.append(b); n["fix"] += 1; continue
    out.append((k[0], k[1], lab, "drop", lab, "0", "0")); n["drop-disagree"] += 1
with open(sys.argv[3], "w") as f:
    for r in out: f.write("\t".join(r) + "\n")
print(n)
