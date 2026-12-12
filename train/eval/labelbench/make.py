"""make.py OUT: label-swap benchmark for the label fixer. Audio features are untouched (symlinked); only the label
# Paths below point at the session scratchpad that held the held-out features; change S for another machine.
in each shard's json changes. Sources: held-out pro readers (dev and test readers, never trained on), whose labels
are ~97% right. truth.tsv: shard index true_span kind given_span (kind: keep, near, far, other, over_next, over_prev)."""
import json, os, random, sys
S = "/tmp/claude-0/s/023474027025/scratchpad"; out = sys.argv[1]; os.makedirs(out, exist_ok=True)
ref = json.load(open("/home/user/quran-voice/data/ref-clean.json"))
last = {}
for v in ref["verses"]: s, a = int(v["surah"]), int(v["ayah"]); last[s] = max(last.get(s, 0), a)
if len(sys.argv) > 2 and sys.argv[2] == "phone":
    # never-trained tlog bench shards; only clips whose label both clean-c8 and clean-r3 accept (allowed[shard])
    src = [f"{S}/eval/feats-phone/clean-00021", f"{S}/dev/feats41/clean-00041"]
    allowed = {}
    for shard, d in (("clean-00021", "eval/aud21"), ("clean-00041", "dev/aud41")):
        def ok(r):
            e, L, H, pe = int(r[4]), int(r[5]), int(r[8]), int(r[14])
            return (H < 6 and L < 10 and e <= 1) or (H >= 6 and pe / H <= 0.3)
        A = [{r[1]: ok(r) for r in (l.rstrip("\n").split("\t") for l in open(f"{S}/{d}-{m}.tsv"))} for m in ("clean-c8", "r3-sw")]
        allowed[shard] = {int(i) for i in A[0] if A[0][i] and A[1].get(i)}
else:
    src = [f"{S}/qual/feats-qa/{r}" for r in ["Ibrahim_Akhdar", "Khaalid_Abdullaah_al-Qahtaanee", "Muhammad_Jibreel"]]
    src += [f"{S}/eval/feats-pro/{f[:-5]}" for f in sorted(os.listdir(f"{S}/eval/feats-pro")) if f.endswith(".json")]
    allowed = None
rng = random.Random(20261212); truth = []
# unit length of every single ayah, from shards' own stored units where known (for "other": similar length)
for p in src:
    name = os.path.basename(p); j = json.load(open(p + ".json"))
    os.symlink(p + ".f16", f"{out}/{name}.f16")
    if allowed is not None: j = [u for i, u in enumerate(j) if i in allowed[name] and u["ayah_to"] == u["ayah_from"]]
    for i, u in enumerate(j):
        s, a = u["surah"], u["ayah_from"]
        if u["ayah_to"] != a: continue
        k = rng.choices(["keep", "near", "far", "other", "over_next", "over_prev"], [40, 12, 12, 12, 12, 12])[0]
        g = (s, a, a)
        if k == "near" and last[s] > 1:
            b = a + rng.choice([-2, -1, 1, 2]); b = min(max(b, 1), last[s]); g = (s, b, b) if b != a else (s, a % last[s] + 1, a % last[s] + 1)
        elif k == "far" and last[s] > 8:
            b = a
            while abs(b - a) < 4: b = rng.randint(1, last[s])
            g = (s, b, b)
        elif k == "other":
            t = s
            while t == s: t = rng.randint(1, 114)
            b = rng.randint(1, last[t]); g = (t, b, b)
        elif k == "over_next" and a < last[s]: g = (s, a, a + 1)
        elif k == "over_prev" and a > 1: g = (s, a - 1, a)
        else: k = "keep"
        u["surah"], u["ayah_from"], u["ayah_to"] = g
        truth.append((name, i, f"{s}:{a}-{a}", k, f"{g[0]}:{g[1]}-{g[2]}", u["units"] if isinstance(u["units"], int) else len(u["units"])))
    json.dump(j, open(f"{out}/{name}.json", "w"))
with open(f"{out}/truth.tsv", "w") as f:
    for t in truth: f.write("\t".join(map(str, t)) + "\n")
from collections import Counter; print(len(truth), Counter(t[3] for t in truth))
