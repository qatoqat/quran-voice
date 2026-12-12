#!/usr/bin/env python3
"""Held-out evaluation for the clean model: nothing from Quran Foundation or quran.com, and no older model.

Truth comes only from data/ref-clean.json (Tanzil words) and from how the test audio is built:
  pro    held-out zaibihassan/Quranic-Recitation-Data readers (Apache-2.0), never prepped for training. Each item is
         a run of consecutive verse clips of one reader, joined with 0.5 s of silence, so every ayah's start and end
         time is known exactly. The dataset's own word timings are NOT used (their source is not stated).
  phone  deepdml/tlog-clean-sf16k bench shards (tarteel-ai/tlog, CC-BY-4.0), never trained on: one ayah per clip,
         placed by its file name <surah>_<ayah>_<id>.

Usage:
  clean_eval.py pro-audio  --ref R --out DIR [--readers N] [--passages 2] [--ayahs 6]
  clean_eval.py phone-audio --ref R --out DIR --parquet P [P...] [--n 300]
  clean_eval.py run   --qv BIN --run RUNDIR --ref R --dir DIR [--page]     runs `qv follow` on every item
  clean_eval.py score --ref R --dir DIR [--tag TAG]                         prints and writes score-TAG.json

Metrics (per item, then pooled; Wilson intervals where a rate is a proportion of items):
  words tracked    share of the item's words the pointer showed while their ayah was being recited (its window,
                   to 1.0 s after its end): exact-word tracking
  ayah ends        share of ayah ends where, 0.4 s after the ayah's audio ends, the pointer is on that ayah's last
                   two words or the next ayah's first two
  wrong jumps      pointer moves to an ayah that is not the one being recited nor its neighbours (per minute and
                   per item)
  first lock       seconds to the first pointer on the right ayah
"""
import argparse, json, math, os, random, re, subprocess, sys, urllib.parse, urllib.request, wave

HELD_ZAIB = ["Adel_Kalbani__Murattal", "Bandar_Baleela__Murattal", "Idris_Abkar__Murattal", "Abdulbadi_Ghailan__Murattal",
             "Ahmed_Diban__Murattal", "Haitham_Al_Dukhin__Murattal", "Okasha_Kameny__Murattal", "Abdullah_Al_Qarafi__Murattal",
             "Ahmed_Al_Ruzaiqi__Murattal", "Hamad_Sinan__Murattal", "Mohamed_Ellhidan__Murattal", "Ahmed_Al_Haddad__Murattal",
             "Mukhtar_Al_Hajj__Murattal", "Wadee_Hammadi_Al_Yamani__Murattal", "Muhammad_Al_Luhaidan__Murattal"]
ZAIB = "https://huggingface.co/datasets/zaibihassan/Quranic-Recitation-Data/resolve/main"
SR = 16000


def load_ref(p):
    r = json.load(open(p))
    nwords = {}
    for w in r["words"]:
        k = (w["surah"], w["ayah"])
        nwords[k] = max(nwords.get(k, 0), w["pos"])
    return nwords


def to_pcm(data):
    return subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(SR), "-f", "s16le", "pipe:1"],
                          input=data, capture_output=True, check=True).stdout


def write_wav(path, pcm):
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm)


def get(url):
    for i in range(5):
        try:
            return urllib.request.urlopen(url, timeout=60).read()
        except Exception:
            if i == 4:
                raise


def pro_audio(a):
    nwords = load_ref(a.ref)
    ayahs = {}
    for s, ay in nwords:
        ayahs[s] = max(ayahs.get(s, 0), ay)
    names = dict(l.rstrip("\n").split("\t") for l in open(a.names))
    os.makedirs(a.out, exist_ok=True)
    gap = b"\0\0" * int(0.5 * SR)
    for reader in HELD_ZAIB[: a.readers]:
        rng = random.Random("clean-eval " + reader)
        for k in range(a.passages):
            s = rng.choice([s for s in ayahs if ayahs[s] >= a.ayahs])
            a0 = rng.randint(1, ayahs[s] - a.ayahs + 1)
            item = f"{reader}-{s:03d}-{a0:03d}"
            if os.path.exists(f"{a.out}/{item}.json"):
                continue
            pcm, spans = gap, []
            try:
                for ay in range(a0, a0 + a.ayahs):
                    url = f"{ZAIB}/{urllib.parse.quote(names[reader])}/Verses/{s:03d}/{s:03d}{ay:03d}.opus"
                    x = to_pcm(get(url))
                    t0 = len(pcm) / 2 / SR
                    pcm += x
                    spans.append([s, ay, t0, len(pcm) / 2 / SR])
                    pcm += gap
            except Exception as e:
                print("skip", item, e, file=sys.stderr)
                continue
            write_wav(f"{a.out}/{item}.wav", pcm)
            json.dump({"kind": "pro", "reader": reader, "spans": spans}, open(f"{a.out}/{item}.json", "w"))
            print(item, f"{len(pcm) / 2 / SR:.1f} s")


def phone_audio(a):
    import pyarrow.parquet as pq
    os.makedirs(a.out, exist_ok=True)
    nwords = load_ref(a.ref)
    rows = []
    for p in a.parquet:
        t = pq.read_table(p, columns=["audio"])
        for i, x in enumerate(t.column("audio").to_pylist()):
            m = re.match(r"(\d+)_(\d+)_", os.path.basename(x["path"]))
            if m and (int(m[1]), int(m[2])) in nwords:
                rows.append((os.path.basename(p), i, int(m[1]), int(m[2]), x))
    random.Random("clean-eval phone").shuffle(rows)
    gap = b"\0\0" * int(0.5 * SR)
    n = 0
    for shard, i, s, ay, x in rows:
        if n >= a.n:
            break
        try:
            pcm = to_pcm(x["bytes"])
        except Exception:
            continue
        secs = len(pcm) / 2 / SR
        if not 1.0 <= secs <= 30:
            continue
        item = f"tlog-{shard.split('.')[0]}-{i:05d}"
        write_wav(f"{a.out}/{item}.wav", gap + pcm + gap)
        json.dump({"kind": "phone", "reader": item, "spans": [[s, ay, 0.5, 0.5 + secs]]}, open(f"{a.out}/{item}.json", "w"))
        n += 1
    print(n, "phone items")


def run(a):
    tag = "page" if a.page else "cold"
    for f in sorted(os.listdir(a.dir)):
        if not f.endswith(".json") or f.startswith("score"):
            continue
        item = f[:-5]
        out = f"{a.dir}/{item}.{a.name}.{tag}.txt"
        if os.path.exists(out) and not a.force:
            continue
        env = dict(os.environ)
        if a.page:  # the app's visible-page prior: the passage and up to 3 ayahs either side, inside its surah
            sp = json.load(open(f"{a.dir}/{f}"))["spans"]
            s, lo, hi = sp[0][0], max(1, sp[0][1] - 3), sp[-1][1] + 3
            last = max(ay for (ss, ay) in REF if ss == s)
            env["QV_PAGE"] = f"{s}:{lo}-{s}:{min(hi, last)}"
        r = subprocess.run([a.qv, "follow", f"{a.dir}/{item}.wav", "--run", a.run, "--reference", a.ref], capture_output=True, text=True, env=env)
        open(out, "w").write(r.stdout + ("\n#stderr " + r.stderr.replace("\n", "\n#stderr ") if r.returncode else ""))
        print(item, tag, len(r.stdout.splitlines()), "changes", "" if r.returncode == 0 else "FAILED", flush=True)


EV = re.compile(r"^\s*([\d.]+)s\s+(\d+):(\d+):(\d+)\s+.*?\b(Searching|Tentative|Locked|Drifting|Paused)\b")


def wilson(k, n):
    if n == 0:
        return (0.0, 0.0)
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * (c - h), 1), round(100 * (c + h), 1))


def score_item(spans, events, nwords):
    order = [(s, ay) for s, ay, _, _ in spans]
    idx = {k: i for i, k in enumerate(order)}
    def true_at(t):
        for i, (_, _, t0, t1) in enumerate(spans):
            if t < t1 + 0.25:
                return i
        return len(spans) - 1
    wrong, first, prev = 0, None, None
    # shown = what a front end displays: a formula (surah 0: ta'awwudh, basmala before a surah) is never displayed
    shown = [(t, (s, ay, w), st) for t, s, ay, w, st in events if st in ("Tentative", "Locked", "Drifting") and s != 0]
    for t, (s, ay, w), st in shown:
        i = true_at(t)
        j = idx.get((s, ay))
        if j is not None and abs(j - i) <= 1:
            if first is None and j == i:
                first = t
        elif (s, ay) != prev:   # a wrong jump: the pointer moves into an ayah that is not being recited nor a neighbour
            wrong += 1
        prev = (s, ay)
    tracked = 0
    total = sum(nwords[(s, ay)] for s, ay in order)
    for k, (s, ay, t0, t1) in enumerate(spans):
        for w in range(1, nwords[(s, ay)] + 1):
            if any(e[1] == (s, ay, w) and t0 - 0.25 <= e[0] <= t1 + 1.0 for e in shown):
                tracked += 1
    ends = 0
    for k, (s, ay, t0, t1) in enumerate(spans):
        t = t1 + 0.4
        cur = None
        for e in shown:
            if e[0] <= t:
                cur = e[1]
        n = nwords[(s, ay)]
        nxt = order[k + 1] if k + 1 < len(order) else None
        if cur and ((cur[:2] == (s, ay) and cur[2] >= n - 1) or (nxt and cur[:2] == nxt and cur[2] <= 2)):
            ends += 1
    secs = spans[-1][3] - spans[0][2]
    return {"words": total, "tracked": tracked, "ayah_ends": len(spans), "ends_hit": ends, "wrong": wrong,
            "secs": secs, "first_lock": first, "changes": len(events)}


REF = {}


def score(a):
    nwords = load_ref(a.ref)
    res = {}
    for f in sorted(os.listdir(a.dir)):
        m = re.match(rf"(.*)\.{re.escape(a.name)}\.(cold|page)\.txt$", f)
        if not m:
            continue
        item, tag = m[1], m[2]
        truth = json.load(open(f"{a.dir}/{item}.json"))
        events = []
        for l in open(f"{a.dir}/{f}"):
            e = EV.match(l)
            if e:
                events.append((float(e[1]), int(e[2]), int(e[3]), int(e[4]), e[5]))
        r = score_item(truth["spans"], events, nwords)
        r.update(kind=truth["kind"], reader=truth["reader"])
        res.setdefault((truth["kind"], tag), []).append(r)
    out = {}
    for (kind, tag), rs in sorted(res.items()):
        W, T = sum(r["words"] for r in rs), sum(r["tracked"] for r in rs)
        E, H = sum(r["ayah_ends"] for r in rs), sum(r["ends_hit"] for r in rs)
        wr, mins = sum(r["wrong"] for r in rs), sum(r["secs"] for r in rs) / 60
        locked = [r["first_lock"] for r in rs if r["first_lock"] is not None]
        readers = len({r["reader"].split("-")[0] if kind == "pro" else r["reader"] for r in rs})
        items_wrong = sum(1 for r in rs if r["wrong"] > 0)
        s = {"items": len(rs), "readers": readers if kind == "pro" else "unknown (tlog has no speaker IDs)", "minutes": round(mins, 1),
             "words": W, "words_tracked_pct": round(100 * T / max(W, 1), 1),
             "ayah_ends": E, "ayah_ends_hit_pct": round(100 * H / max(E, 1), 1), "ayah_ends_ci": wilson(H, E),
             "wrong_jumps": wr, "wrong_per_min": round(wr / max(mins, 1e-9), 2), "items_with_wrong_pct": round(100 * items_wrong / len(rs), 1),
             "items_with_wrong_ci": wilson(items_wrong, len(rs)),
             "locked_items_pct": round(100 * len(locked) / len(rs), 1), "locked_ci": wilson(len(locked), len(rs)),
             "median_first_lock_s": round(sorted(locked)[len(locked) // 2], 2) if locked else None}
        # item-level bootstrap-free spread for words tracked: share of items at >= 90%
        good = sum(1 for r in rs if r["tracked"] >= 0.9 * r["words"])
        s["items_ge90pct_words"] = good
        s["items_ge90pct_ci"] = wilson(good, len(rs))
        out[f"{kind}/{tag}"] = s
        print(f"{a.name} {kind}/{tag}: " + json.dumps(s, ensure_ascii=False))
    json.dump(out, open(f"{a.dir}/score-{a.name}.json", "w"), indent=1)


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    x = sp.add_parser("pro-audio"); x.add_argument("--ref", required=True); x.add_argument("--out", required=True)
    x.add_argument("--names", required=True); x.add_argument("--readers", type=int, default=15)
    x.add_argument("--passages", type=int, default=2); x.add_argument("--ayahs", type=int, default=6)
    x = sp.add_parser("phone-audio"); x.add_argument("--ref", required=True); x.add_argument("--out", required=True)
    x.add_argument("--parquet", nargs="+", required=True); x.add_argument("--n", type=int, default=300)
    for c in ("run", "score"):
        x = sp.add_parser(c); x.add_argument("--ref", required=True); x.add_argument("--dir", required=True)
        x.add_argument("--name", required=True, help="the model's name in the output files")
        if c == "run":
            x.add_argument("--qv", required=True); x.add_argument("--run", required=True)
            x.add_argument("--page", action="store_true"); x.add_argument("--force", action="store_true")
    a = p.parse_args()
    if a.cmd in ("run",):
        for (s, ay) in load_ref(a.ref):
            REF[(s, ay)] = 1
    {"pro-audio": pro_audio, "phone-audio": phone_audio, "run": run, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
