import sys
exec(open(sys.argv.pop(1) + '/onsets2.py').read())
import collections
g = collections.defaultdict(list)
for x in R:
    if x['jn'] is not None:
        g[x['jn'] % CHUNK].append(x['jn'] * F - x['o'])
# position of the onset itself in its chunk vs. spike position
for k in range(CHUNK):
    v = g[k]
    print(f'  spike pos {k}: n={len(v):3d} median spike-onset {np.median(v)*1000 if v else float("nan"):5.0f} ms')
d = collections.Counter()
for x in R:
    if x['jn'] is None: continue
    oj = int(x['o'] / F)
    d[(oj // CHUNK != x['jn'] // CHUNK, x['jn'] % CHUNK == 0)] += 1
print('  (spike in later chunk than onset frame, spike at pos 0):', dict(d))
