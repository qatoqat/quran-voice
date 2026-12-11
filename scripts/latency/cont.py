import json, sys, re
import numpy as np
sys.argv = sys.argv
D, RECS, CHUNK, BIAS = sys.argv[1], sys.argv[2].split(','), int(sys.argv[3]), float(sys.argv[4])
exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'onsets2.py')).read().split("R = []")[0].replace("D, RECS, CHUNK = sys.argv[1], sys.argv[2].split(','), int(sys.argv[3])", ""))
rows = []
for r in RECS:
    words = timing(r)
    idx = {w[0]: i for i, w in enumerate(words)}
    fr = posts(r)
    loc, state = follow(r, len(fr), idx)
    msgs = listen(r, idx)
    for i in range(1, len(words)):
        key, T, E = words[i]
        if T - words[i - 1][2] >= 0.3 or key not in forms:
            continue
        o = T - BIAS
        con = forms[key][0]
        cand = {UNITS[con[0]]}
        prevT = words[i - 1][1]
        j0 = max(0, int(max(o - 0.4, prevT + 0.5 * (T - prevT) - BIAS) / F))
        ja = next((j for j in range(j0, min(len(fr), j0 + 50)) if any(fr[j].get(u, 0) >= 0.5 for u in cand)), None)
        jb = next((j for j in range(j0, min(len(fr), j0 + 75)) if state[j] == 'Locked' and i <= loc[j] <= i + 3), None)
        tc = next((t for t, li, s in msgs if t > o - 0.6 and s != 'Searching' and i <= li <= i + 3), None)
        rows.append((o, ja, jb, tc))
A = [x for x in rows if x[1] is not None]
B = [x for x in rows if x[2] is not None]
C = [x for x in rows if x[3] is not None]
print(f'chunk {CHUNK}, continuous words (gap < 0.3 s), onset = timestamp - {BIAS*1000:.0f} ms: {len(rows)} words')
print(' (a) first-unit spike frame start - onset           ', pct([x[1] * F - x[0] for x in A]))
print(' (a) live posterior out - onset                     ', pct([avail(x[1]) - x[0] for x in A]))
print(' (b) live Locked on word (lead 0) - onset           ', pct([avail(x[2]) - x[0] for x in B]))
print(' (c) qv listen msg (display lead on) out - onset    ', pct([x[3] + 0.085 - x[0] for x in C]))
AB = [x for x in rows if x[1] is not None and x[2] is not None]
print(' tracker: lock frame - spike frame                  ', pct([(x[2] - x[1]) * F for x in AB]))
