import sys, collections
exec(open(sys.argv.pop(1) + '/onsets2.py').read())
print('--- onset position in chunk -> first-unit spike chunk offset, evidence ms at onset chunk release')
t = collections.defaultdict(collections.Counter)
for x in R:
    oj = int(x['o'] / F)
    k = oj % CHUNK
    if x['ja'] is None: t[k]['del'] += 1; continue
    d = x['ja'] // CHUNK - oj // CHUNK
    t[k][min(d, 2)] += 1
for k in range(CHUNK):
    ev = (CHUNK - k) * 40 + 45 - 20  # ms of audio after a mid-frame onset available at the onset chunk's release
    print(f'  onset pos {k}: evidence~{ev:3d}ms', dict(t[k]))
