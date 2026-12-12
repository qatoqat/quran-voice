import json, os, sys, importlib.util
spec = importlib.util.spec_from_file_location("ce", "/home/user/quran-voice/train/eval/clean_eval.py"); ce = importlib.util.module_from_spec(spec); spec.loader.exec_module(ce)
nw = ce.load_ref("/home/user/quran-voice/data/ref-clean.json")
D=sys.argv[1]; tag=sys.argv[2]
items = sorted(f[:-5] for f in os.listdir(D) if f.endswith(".json"))
for it in items:
    j=json.load(open(f"{D}/{it}.json")); rec=[(s,a) for s,a,_,_ in j["spans"]]
    need={(s,a,w) for s,a in rec for w in range(1,nw[(s,a)]+1)}
    row=[]
    for name in sys.argv[3:]:
        seen=set()
        for l in open(f"{D}/{it}.{name}.{tag}.txt"):
            e=ce.EV.match(l)
            if e and e[5] in ("Tentative","Locked","Drifting") and int(e[2])!=0: seen.add((int(e[2]),int(e[3]),int(e[4])))
        row.append(f"{100*len(need&seen)/len(need):5.1f}")
    print(f"{it:40s} {rec[0][0]:3d} {len(need):5d}", *row)
