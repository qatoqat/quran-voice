"""jumps.py DIR NAME TAG: where wrong jumps go (same surah near/far, other surah) and how long they stay shown."""
import json, os, sys, collections, importlib.util
spec = importlib.util.spec_from_file_location("ce", "/home/user/quran-voice/train/eval/clean_eval.py"); ce = importlib.util.module_from_spec(spec); spec.loader.exec_module(ce)
D, name, tag = sys.argv[1:4]; C = collections.Counter(); durs = collections.defaultdict(list); ex = []
for f in sorted(os.listdir(D)):
    if not f.endswith(f".{name}.{tag}.txt"): continue
    it = f.split(".")[0]; j = json.load(open(f"{D}/{it}.json")); rec = {(s, a) for s, a, _, _ in j["spans"]}
    ok = {(s, a + d) for s, a in rec for d in (-1, 0, 1)} | {(1, 1), (27, 30)}
    sh = [(float(e[1]), (int(e[2]), int(e[3])), e[5]) for e in map(ce.EV.match, open(f"{D}/{f}")) if e and e[5] in ("Tentative", "Locked", "Drifting") and int(e[2]) != 0]
    i = 0
    while i < len(sh):
        t, sa, st = sh[i]
        if sa not in ok and (i == 0 or sh[i-1][1] != sa):
            k = i
            while k + 1 < len(sh) and sh[k+1][1] == sa: k += 1
            s0 = min(rec)[0]
            kind = "other surah" if sa[0] != s0 else ("same surah, <=5 ayahs off" if min(abs(sa[1]-a) for s, a in rec) <= 5 else "same surah, far")
            C[kind] += 1; durs[kind].append(sh[k][0] - t); ex.append((it, t, sa, st, round(sh[k][0]-t, 1)))
            i = k
        i += 1
for k, v in C.most_common(): d = sorted(durs[k]); print(f"{k:28s} {v:4d}  median shown {d[len(d)//2]:.1f} s, >2 s: {sum(x > 2 for x in d)}")
for e in ex[:12]: print(e)
