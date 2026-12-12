"""score_tf.py DIR NAME...: scores without ayah timings, for whole recordings labelled only with the ayahs recited.
words tracked: share of recited words (listed ayahs minus annotated omissions) the tracker ever showed;
wrong jumps: moves of the shown pointer into an ayah that is neither recited nor next to one (1:1 and 27:30, the basmala, never count);
first lock: first time the shown pointer is on a recited ayah. Shown = Tentative/Locked/Drifting (as clean_eval); NAME@L counts Locked only; a formula (surah 0), which front ends never display, is not shown."""
import json, os, re, sys, wave, importlib.util
spec = importlib.util.spec_from_file_location("ce", "/home/user/quran-voice/train/eval/clean_eval.py"); ce = importlib.util.module_from_spec(spec); spec.loader.exec_module(ce)
nw = ce.load_ref("/home/user/quran-voice/data/ref-clean.json")
D = sys.argv[1]
items = sorted(f[:-5] for f in os.listdir(D) if f.endswith(".json") and not f.startswith("score"))
for name in sys.argv[2:]:
    for tag in ("page", "cold"):
        W = T = wrong = secs = with_wrong = n = 0; locks = []; per_reader = {}
        for it in items:
            base, states = (name[:-2], ("Locked",)) if name.endswith("@L") else (name, ("Tentative", "Locked", "Drifting"))
            p = f"{D}/{it}.{base}.{tag}.txt"
            if not os.path.exists(p): continue
            j = json.load(open(f"{D}/{it}.json")); rec = [(s, a) for s, a, _, _ in j["spans"]]
            ok = {(s, a + d) for s, a in rec for d in (-1, 0, 1)} | {(1, 1), (27, 30)}  # a basmala read before a surah is 1:1's text
            need = set()
            for s, a in rec:
                n_ours = nw[(s, a)]; om, nref = j.get("omit", {}).get(f"{s}:{a}", [[], n_ours])
                gone = {min(n_ours, max(1, round((i + 0.5) * n_ours / max(nref, 1) + 0.5))) for i in om}
                need |= {(s, a, w) for w in range(1, n_ours + 1) if w not in gone}
            shown = []
            for l in open(p):
                e = ce.EV.match(l)
                if e and e[5] in states and int(e[2]) != 0: shown.append((float(e[1]), (int(e[2]), int(e[3])), int(e[4])))
            seen = {(s, a, w) for _, (s, a), w in shown}
            w_items = 0; prev = None; first = None
            for t, sa, w in shown:
                if sa in set(rec) and first is None: first = t
                if sa not in ok and sa != prev: w_items += 1
                prev = sa
            wf = wave.open(f"{D}/{it}.wav"); dur = wf.getnframes() / wf.getframerate()
            W += len(need); T += len(need & seen); wrong += w_items; secs += dur; n += 1; with_wrong += w_items > 0
            if first is not None: locks.append(first)
            r = j["reader"].split("-")[0]; pr = per_reader.setdefault(r, [0, 0, 0, 0.0]); pr[0] += len(need); pr[1] += len(need & seen); pr[2] += w_items; pr[3] += dur
        if not n: continue
        locks.sort()
        print(f"{name:14s} {tag:4s} n={n:3d} {secs/60:5.1f} min | words {100*T/W:5.1f}% | wrong/min {wrong/(secs/60):5.2f} | items with wrong {100*with_wrong/n:5.1f}% | lock {locks[len(locks)//2] if locks else None} | locked {100*len(locks)/n:.0f}% | "
              + " ".join(f"{r}: {100*v[1]/v[0]:.1f}%/{v[2]/(v[3]/60):.2f}" for r, v in sorted(per_reader.items())))
