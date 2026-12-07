import json, re, sys, wave
import numpy as np

REPO = __import__('os').environ.get('QV_REPO', '.')  # run from the repo root, or set QV_REPO
D = sys.argv[1]
RECS = sys.argv[2].split(',')
CHUNK = int(sys.argv[3])
UNITS = ["_", "'", "b", "t", "th", "j", "H", "kh", "d", "dh", "r", "z", "s", "sh", "S", "D", "T", "Z",
         "E", "g", "f", "q", "k", "l", "m", "n", "h", "w", "y", "a", "i", "u", "A", "I", "U", "N"]
F = 0.04
PTHR = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5

ref = json.load(open(f'{REPO}/data/ref.json'))
forms = {(w['surah'], w['ayah'], w['pos']): (w['connected'], w['start']) for w in ref['words']}


def timing(r):
    j = json.load(open(f'{REPO}/data/eval/abdal/{r}.json'))
    out = []
    for v in j['verses']:
        s, a = map(int, v['key'].split(':'))
        for w in v['words']:
            out.append(((s, a, w['wordIndex']), w['startTime'] / 1000, w['endTime'] / 1000))
    return out


def posts(r):
    fr = []
    for line in open(f'{D}/post-{r}-c{CHUNK}.txt'):
        p = line.split()
        if len(p) < 2:
            continue
        d = {}
        for x in p[1:]:
            u, v = x.rsplit(':', 1)
            d[u] = float(v)
        fr.append(d)
    return fr


def follow(r, n, idx):
    loc = np.full(n, -1)
    state = ['None'] * n
    ev = []
    for line in open(f'{D}/follow-{r}-c{CHUNK}.txt'):
        m = re.match(r'\s*([\d.]+)s\s+(\d+):(\d+):(\d+)\s+.*?\s(Searching|Tentative|Locked|Drifting|Paused) conf', line)
        if m:
            ev.append((round(float(m.group(1)) / F), (int(m.group(2)), int(m.group(3)), int(m.group(4))), m.group(5)))
    k, cur = 0, (-1, 'None')
    for j in range(n):
        while k < len(ev) and ev[k][0] <= j:
            cur = (idx.get(ev[k][1], -1), ev[k][2])
            k += 1
        loc[j], state[j] = cur
    return loc, state


def avail(j, built=True):
    m = (j // CHUNK + 1) * CHUNK
    return m * F + (0.085 if built else 0.045)


def energy_onsets(r, words):
    w = wave.open(f'{REPO}/data/eval/abdal/{r}.wav')
    assert w.getframerate() == 16000
    x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
    if w.getnchannels() == 2:
        x = x.reshape(-1, 2).mean(1)
    e = 10 * np.log10(np.array([np.mean(x[i:i + 160] ** 2) + 1e-3 for i in range(0, len(x) - 160, 160)]))
    floor = np.percentile(e, 10)
    speech = np.percentile(e, 80)
    thr = floor + 0.25 * (speech - floor)
    out = []
    for i, (loc, s, en) in enumerate(words):
        if i == 0 or s - words[i - 1][2] < 0.3:
            continue
        a = int(words[i - 1][2] * 100) + 5
        b = int(min(s + 0.5, en) * 100)
        seg = np.where(e[a:b] > thr)[0]
        if len(seg):
            out.append((a + seg[0]) / 100 - s)
    return out


rows = []
eon = []
for r in RECS:
    words = timing(r)
    idx = {w[0]: i for i, w in enumerate(words)}
    fr = posts(r)
    n = len(fr)
    loc, state = follow(r, n, idx)
    eon += energy_onsets(r, words)
    for i, (key, T, E) in enumerate(words):
        if i == 0 or key not in forms:
            continue
        pause = T - words[i - 1][2] >= 0.3
        con, st = forms[key]
        form = st if pause else con
        cand = {UNITS[form[0]]}
        if UNITS[form[0]] == "'" and len(form) > 1:
            cand.add(UNITS[form[1]])
        prevT = words[i - 1][1]
        ws = max(words[i - 1][2], T - 0.6) if pause else max(T - 0.6, prevT + 0.5 * (T - prevT))
        j0 = max(0, int(ws / F))
        j1 = min(n, int((E + 0.3) / F) + 1)
        ja = next((j for j in range(j0, j1) if any(fr[j].get(u, 0) >= PTHR for u in cand)), None)
        jb = next((j for j in range(j0, min(n, j0 + 75)) if state[j] == 'Locked' and i <= loc[j] <= i + 3), None)
        jc = next((j for j in range(j0, min(n, j0 + 75)) if state[j] != 'Searching' and i <= loc[j] <= i + 3), None)
        rows.append(dict(r=r, i=i, T=T, pause=pause, ja=ja, jb=jb, jc=jc))


def pct(v):
    v = np.array([x for x in v if x is not None])
    if len(v) == 0:
        return 'n=0'
    q = np.percentile(v, [10, 50, 90]) * 1000
    return f'n={len(v):4d} p10 {q[0]:6.0f} p50 {q[1]:6.0f} p90 {q[2]:6.0f} mean {v.mean()*1000:6.0f} ms'


print(f'chunk {CHUNK}, emission threshold P>={PTHR}, recordings {RECS}')
print('energy onset - timestamp at post-pause words (timestamp bias check):', pct(eon))
for name, sel in [('all', lambda x: True), ('continuous', lambda x: not x['pause']), ('after pause>=0.3s', lambda x: x['pause'])]:
    R = [x for x in rows if sel(x)]
    print(f'--- {name}: {len(R)} words; first unit found {sum(x["ja"] is not None for x in R)}, locked found {sum(x["jb"] is not None for x in R)}')
    a = [(x['ja'] + 1) * F - x['T'] for x in R if x['ja'] is not None]
    print(' (a) emission: end of first-unit frame - onset         ', pct(a))
    print(' (a) as available live (chunk end + 85 ms) - onset     ', pct([avail(x['ja']) - x['T'] for x in R if x['ja'] is not None]))
    print(' (b) Locked on word, offline frame end - onset         ', pct([(x['jb'] + 1) * F - x['T'] for x in R if x['jb'] is not None]))
    print(' (b) Locked on word, live (chunk end + 85 ms) - onset  ', pct([avail(x['jb']) - x['T'] for x in R if x['jb'] is not None]))
    print(' (b) same, if gated at model need (chunk end + 45 ms)  ', pct([avail(x['jb'], False) - x['T'] for x in R if x['jb'] is not None]))
    print(' (c) pointer on word any state, live - onset           ', pct([avail(x['jc']) - x['T'] for x in R if x['jc'] is not None]))
    B = [x for x in R if x['ja'] is not None and x['jb'] is not None]
    em = [(x['ja'] + 1) * F - x['T'] for x in B]
    wait = [avail(x['ja']) - (x['ja'] + 1) * F for x in B]
    inch = [(((x['ja'] // CHUNK) + 1) * CHUNK - x['ja'] - 1) * F for x in B]
    trk = [avail(x['jb']) - avail(x['ja']) for x in B]
    trkf = [(x['jb'] - x['ja']) * F for x in B]
    tot = [avail(x['jb']) - x['T'] for x in B]
    print(f'  decomposition over {len(B)} words with both (means): total {np.mean(tot)*1000:.0f} = emission {np.mean(em)*1000:.0f}'
          f' + chunk wait {np.mean(wait)*1000:.0f} (in-chunk {np.mean(inch)*1000:.0f} + fbank/conv 45 + gate 40) + tracker {np.mean(trk)*1000:.0f} ms')
    print('   tracker lag in frames (lock frame - emission frame)  ', pct(trkf))
    print(f'   lock before first-unit emission: {sum(t < 0 for t in trkf)}, same frame {sum(t == 0 for t in trkf)}, later {sum(t > 0 for t in trkf)}')
