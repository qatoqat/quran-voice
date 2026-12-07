"""Latency at acoustic onsets after silence (energy-detected), Abdal public recordings."""
import json, re, sys, wave
import numpy as np

REPO = __import__('os').environ.get('QV_REPO', '.')  # run from the repo root, or set QV_REPO
D, RECS, CHUNK = sys.argv[1], sys.argv[2].split(','), int(sys.argv[3])
GATE = 0.040  # listen.rs:512 total_out > done + step: one more output frame than the step needs
UNITS = ["_", "'", "b", "t", "th", "j", "H", "kh", "d", "dh", "r", "z", "s", "sh", "S", "D", "T", "Z",
         "E", "g", "f", "q", "k", "l", "m", "n", "h", "w", "y", "a", "i", "u", "A", "I", "U", "N"]
F = 0.04
ref = json.load(open(f'{REPO}/data/ref.json'))
forms = {(w['surah'], w['ayah'], w['pos']): (w['connected'], w['start']) for w in ref['words']}


def wavpath(r):
    return f'{REPO}/data/eval/abdal/{r}.wav' if r[0].isdigit() else f'{D}/ea/{r}.wav'


def timing(r):
    if not r[0].isdigit():
        out = []
        for (s_, a), t0, t1 in json.load(open(f'{D}/ea/{r}.ayahs.json')):
            out += [((s_, a, w['pos']), t0 if w['pos'] == 1 else 1e9, t1) for w in ref['words'] if (w['surah'], w['ayah']) == (s_, a)]
        return out
    j = json.load(open(f'{REPO}/data/eval/abdal/{r}.json'))
    return [((int(v['key'].split(':')[0]), int(v['key'].split(':')[1]), w['wordIndex']), w['startTime'] / 1000, w['endTime'] / 1000)
            for v in j['verses'] for w in v['words']]


def posts(r):
    fr = []
    for line in open(f'{D}/post-{r}-c{CHUNK}.txt'):
        p = line.split()
        fr.append({x.rsplit(':', 1)[0]: float(x.rsplit(':', 1)[1]) for x in p[1:]})
    return fr


def follow(r, n, idx):
    ev = []
    for line in open(f'{D}/follow-{r}-c{CHUNK}.txt'):
        m = re.match(r'\s*([\d.]+)s\s+(\d+):(\d+):(\d+)\s+.*?\s(Searching|Tentative|Locked|Drifting|Paused) conf', line)
        if m:
            ev.append((round(float(m.group(1)) / F), (int(m.group(2)), int(m.group(3)), int(m.group(4))), m.group(5)))
    loc, state, k, cur = np.full(n, -1), [''] * n, 0, (-1, '')
    for j in range(n):
        while k < len(ev) and ev[k][0] <= j:
            cur = (idx.get(ev[k][1], -1), ev[k][2])
            k += 1
        loc[j], state[j] = cur
    return loc, state


def listen(r, idx):
    out = []
    for line in open(f'{D}/listen-{r}-c{CHUNK}.txt'):
        if not line.startswith('{"loc"'):
            continue
        m = json.loads(line)
        k = tuple(int(x) for x in m['loc'].split(':'))
        out.append((m['t'], idx.get(k, -1), m['state']))
    return out


def energy(r):
    w = wave.open(wavpath(r))
    x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
    n = len(x) // 160
    return 10 * np.log10((x[:n * 160].reshape(n, 160) ** 2).mean(1) + 1e-2)


def onsets(e):
    lo, hi = np.percentile(e, 10), np.percentile(e, 80)
    sil, on = lo + 0.2 * (hi - lo), lo + 0.4 * (hi - lo)
    out, run = [], 0
    i = 0
    while i < len(e):
        if e[i] < sil:
            run += 1
        else:
            if run >= 25 and e[i:i + 6].min() > sil and e[i:i + 30].max() > on:
                # first 10 ms frame above silence threshold, where the rise to speech starts
                out.append(i / 100)
            run = 0 if e[i] >= sil else run
        i += 1
    return out


def avail(j):
    return ((j // CHUNK) + 1) * CHUNK * F + 0.045 + GATE


def pct(v):
    v = np.array(v)
    q = np.percentile(v, [10, 50, 90]) * 1000
    return f'n={len(v):3d} p10 {q[0]:5.0f} p50 {q[1]:5.0f} p90 {q[2]:5.0f} mean {v.mean()*1000:5.0f} ms'


R = []
for r in RECS:
    words = timing(r)
    idx = {w[0]: i for i, w in enumerate(words)}
    fr = posts(r)
    loc, state = follow(r, len(fr), idx)
    msgs = listen(r, idx)
    e = energy(r)
    if r[0].isdigit():
        pairs = []
        for o in onsets(e):
            c = [(abs(T - o), i) for i, (k, T, E) in enumerate(words) if o - 0.2 <= T <= o + 1.0 and k in forms]
            if c:
                pairs.append((o, min(c)[1]))
    else:
        lo, hi = np.percentile(e, 10), np.percentile(e, 80)
        sil, on = lo + 0.2 * (hi - lo), lo + 0.4 * (hi - lo)
        pairs = []
        for i, (k, T, E) in enumerate(words):
            if T > 1e8:
                continue
            a = int(T * 100)
            f = next((f for f in range(a, min(len(e) - 30, a + 300)) if e[f:f + 6].min() > sil and e[f:f + 30].max() > on and (f < 15 or e[f - 15:f].max() < sil)), None)
            if f is not None:
                pairs.append((f / 100, i))
    for o, i in pairs:
        c = [0]
        if not c:
            continue
        key, T, E = words[i]
        st = forms[key][1]
        cand = {UNITS[st[0]]} | ({UNITS[st[1]]} if UNITS[st[0]] == "'" else set())
        j0 = max(0, int((o - 0.12) / F))
        j1 = min(len(fr), j0 + 50)
        ja = next((j for j in range(j0, j1) if any(fr[j].get(u, 0) >= 0.5 for u in cand)), None)
        jn = next((j for j in range(j0, j1) if fr[j].get('_', 1) < 0.5), None)
        jb = next((j for j in range(j0, j1) if state[j] == 'Locked' and i <= loc[j] <= i + 3), None)
        pre = state[max(0, j0 - 1)] == 'Locked' and i <= loc[max(0, j0 - 1)] <= i + 3
        cur = None
        tc = None
        for (t, li, stt) in msgs:
            if t <= o:
                cur = (li, stt)
                continue
            if t > o + 2:
                break
            if stt != 'Searching' and i <= li <= i + 3:
                tc = t
                break
        cpre = cur is not None and cur[1] != 'Searching' and i <= cur[0] <= i + 3
        R.append(dict(o=o, T=T, ja=ja, jn=jn, jb=jb, pre=pre, i=i, tc=tc, cpre=cpre))

print(f'chunk {CHUNK}: {len(R)} energy onsets after >=250 ms silence matched to a timed word')
print(' timestamp - acoustic onset                          ', pct([x['T'] - x['o'] for x in R]))
A = [x for x in R if x['ja'] is not None]
N = [x for x in R if x['jn'] is not None]
print(f' first unit (P>=0.5) found in 2 s: {len(A)}/{len(R)}; any non-blank: {len(N)}/{len(R)}')
print(' (a) spike frame start - onset (first unit)          ', pct([x['ja'] * F - x['o'] for x in A]))
print(' (a) spike frame start - onset (any non-blank)       ', pct([x['jn'] * F - x['o'] for x in N]))
print(' (a) frame receptive field complete (40j+85ms) - onset', pct([x['ja'] * F + 0.085 - x['o'] for x in A]))
print(' (a) live: posterior out (chunk end+45+gate40) - onset', pct([avail(x['ja']) - x['o'] for x in A]))
B = [x for x in R if x['jb'] is not None and not x['pre']]
print(f' (b) Locked on word: found {len([x for x in R if x["jb"] is not None])}, already shown before onset {sum(x["pre"] for x in R)}')
print(' (b) lock frame start - onset                        ', pct([x['jb'] * F - x['o'] for x in B]))
print(' (b) live: lock out (chunk end+45+gate40) - onset    ', pct([avail(x['jb']) - x['o'] for x in B]))
print(' (b) live without the 40 ms gate                     ', pct([avail(x['jb']) - GATE - x['o'] for x in B]))
C = [x for x in B if x['ja'] is not None]
tot = np.mean([avail(x['jb']) - x['o'] for x in C])
em = np.mean([x['ja'] * F + 0.085 - x['o'] for x in C])
inch = np.mean([((x['ja'] // CHUNK) + 1) * CHUNK * F - (x['ja'] + 1) * F for x in C])
trk = np.mean([avail(x['jb']) - avail(x['ja']) for x in C])
print(f' budget over {len(C)} onsets (means, ms): total {tot*1000:.0f} = spike incl. 85 ms receptive field {em*1000:.0f}'
      f' + in-chunk wait {inch*1000:.0f} + gate 40 + tracker {trk*1000:.0f}')
print(' tracker: lock frame - first-unit frame              ', pct([(x['jb'] - x['ja']) * F for x in C]))
if len(sys.argv) > 4:
    for x in sorted(R, key=lambda x: -((x['jb'] or 999) * F - x['o']))[:14]:
        print(f"  onset {x['o']:7.2f} T {x['T']:7.2f} word#{x['i']} first-unit {None if x['ja'] is None else round(x['ja']*F-x['o'],2)} nonblank {None if x['jn'] is None else round(x['jn']*F-x['o'],2)} lock {None if x['jb'] is None else round(x['jb']*F-x['o'],2)}")

Cc = [x for x in R if x['tc'] is not None and not x['cpre']]
print(f" (c) live listener (qv listen --fast, display lead on): reached {len(Cc)}, shown before onset {sum(x['cpre'] for x in R)}")
print(' (c) message out (t + 85 ms) - onset                 ', pct([x['tc'] + 0.085 - x['o'] for x in Cc]))
