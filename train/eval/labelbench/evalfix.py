"""evalfix.py TRUTH AUDIT FIX: score a fix list against the label-swap truth. A label (kept, trimmed or relabelled)
is right when its target units are within max(2, 10%) edits of the true ayah's: identical ayahs count as right."""
import os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refunits import Ref, edit
R = Ref()
truth = {(r[0], r[1]): r for r in (l.rstrip("\n").split("\t") for l in open(sys.argv[1]))}
aud = {(r[0], r[1]): r for r in (l.rstrip("\n").split("\t") for l in open(sys.argv[2]))}
fix = {(r[0], r[1]): r for r in (l.rstrip("\n").split("\t") for l in open(sys.argv[3]))}
def sp(x): s, ab = x.split(":"); a, b = ab.split("-"); return int(s), int(a), int(b)
def semi(a, b):  # a against any stretch of b (free start/end in b)
    p = [0] * (len(b) + 1)
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1): c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (x != y)))
        p = c
    return min(p)
PART = "--part" in sys.argv
def right(units, true):
    if edit(units, true) <= max(2, 0.1 * len(true)): return True
    return PART and len(units) >= 6 and semi(units, true) <= max(2, 0.1 * len(units))
C = collections.Counter(); byk = collections.defaultdict(collections.Counter); bad = []
for key, t in truth.items():
    if key not in aud: C["not audited"] += 1; continue
    kind = t[3]; true = R.span(*sp(t[2])); given = R.span(*sp(t[4]))
    was_right = right(given, true)
    f = fix.get(key)
    if f is None: out = "kept: right" if was_right else "kept: WRONG label"
    elif f[3] == "drop": out = "dropped: good clip" if was_right else "dropped: bad label"
    else:
        res = R.span(*sp(f[4]))[int(f[5]):int(f[6])]
        ok = right(res, true)
        out = ("fix: RIGHT" if ok else "fix: WRONG") + (" (label was right)" if was_right else "")
        if not ok and len(bad) < 15: bad.append((t[2], kind, t[4], f[3], f[4], f[5], f[6], len(true)))
    C[out] += 1; byk[kind][out] += 1
n = sum(C.values())
for k, v in sorted(C.items()): print(f"  {k:32s} {v:4d} {100*v/n:5.1f}%")
fx = sum(v for k, v in C.items() if k.startswith("fix")); rt = sum(v for k, v in C.items() if k.startswith("fix: RIGHT"))
print(f"precision of applied fixes: {rt}/{fx} = {100*rt/max(fx,1):.1f}%")
wrong_in = C["kept: WRONG label"] + sum(v for k, v in C.items() if k.startswith("fix: WRONG"))
used = C["kept: right"] + C["kept: WRONG label"] + fx
print(f"wrong labels left in training: {wrong_in}/{used} = {100*wrong_in/max(used,1):.1f}%")
print(f"good clips dropped: {C['dropped: good clip']}; bad labels dropped (recoverable): {C['dropped: bad label']}")
for k in sorted(byk): print(" ", k, dict(byk[k]))
for b in bad: print("   wrong fix:", b)
