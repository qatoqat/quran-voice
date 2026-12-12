#!/usr/bin/env python3
"""classify.py AUDIT.tsv [--fix OUT.tsv] [--show K]: sort each utterance of a `qv label-audit` TSV into
keep / trim (the reader recited only part of the label) / relabel (another stretch: same surah preferred) / drop.
Fix list rows: shard  index  label  action(drop|partial|relabel)  span  from  to   (corpus.rs `--relabel`)."""
import sys, collections, random
rows = [l.rstrip("\n").split("\t") for l in open(sys.argv[1])]
fix = sys.argv[sys.argv.index("--fix") + 1] if "--fix" in sys.argv else None
show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 0
C = collections.Counter(); out = []; ex = collections.defaultdict(list)
for r in rows:
    shard, idx, rec, lab = r[0], r[1], r[2], r[3]
    e, L, H = int(r[4]), int(r[5]), int(r[8])
    qspan, qc, qf, qt = r[9], int(r[10]), int(r[11]), int(r[12])
    pe, pf, pt = int(r[14]), int(r[15]), int(r[16])
    sspan, sc, sf, st = r[18], int(r[19]), int(r[20]), int(r[21])
    h = max(H, 1)
    # the best other stretch: the labelled surah's unless the whole Quran has one clearly cheaper
    if sc <= qc + 2: alt = (sspan, sc, sf, st, True)
    else: alt = (qspan, qc, qf, qt, False)
    aspan, ac, af, at, same = alt
    if H < 6 and L < 10 and e <= 1:
        k, act = "keep", None  # a short ayah (Ya-Sin, Ha-Mim) heard right
    elif H < 6:
        k, act = "drop: too little heard", ("drop", lab, 0, 0)
    elif pe / h <= 0.3:
        # the heard part leaves a stretch of the label unheard (an extra ayah, a stop part-way): train on the part
        if pt - pf < 0.85 * L and pt - pf >= 6 and L - (pt - pf) >= 6:
            k, act = "trim: part of label", ("partial", lab, pf, pt)
        else:
            k, act = "keep", None
    elif ac / h <= 0.2 and ac <= 0.6 * pe and at - af >= 0.7 * H and (H >= 10 if same else H >= 15) and aspan != lab:
        k, act = ("relabel: same surah" if same else "relabel: other surah"), ("relabel", aspan, af, at)
    elif pe / h <= 0.45:
        k, act = "keep (noisy)", None
    else:
        k, act = "drop: unmatched", ("drop", lab, 0, 0)
    C[k] += 1
    ex[k].append(r)
    if fix and act:
        out.append((shard, idx, lab, act[0], act[1], act[2], act[3]))
n = len(rows)
print(f"{sys.argv[1]}: {n} utterances")
for k, v in sorted(C.items()):
    print(f"  {k:24s} {v:6d}  {100*v/n:5.1f}%")
if fix:
    with open(fix, "w") as f:
        for o in out: f.write("\t".join(map(str, o)) + "\n")
    print("fix list:", len(out), "->", fix)
random.seed(1)
for k in sorted(ex):
    for r in random.sample(ex[k], min(show, len(ex[k]))):
        print(f"[{k}] {r[1]} lab={r[3]} H={r[8]} lab_cost={r[14]} surah={r[18]} {r[19]} quran={r[9]} {r[10]}\n   H: {r[23][:150]}\n   L: {r[24][:150]}")
