import sys
src = open(sys.argv.pop(1) + '/onsets2.py').read()
exec(src)
# oracle "speech resumed" signal: fires at the first output frame whose receptive field holds >=1 frame (40ms) of speech
def ojf(o):  # frame j covers audio [40j, 40j+85): need 40j+85 >= o+0.04
    return max(0, int(np.ceil((o + 0.04 - 0.085) / F)))
B1 = [x for x in R if x['jb'] is not None and not x['pre'] and x['ja'] is not None]
B0 = [x for x in R if x['jb'] is not None and not x['pre'] and x['ja'] is None]
allB = B1 + B0
for name, S in (('emitted', B1), ('deleted', B0), ('all', allB)):
    print(name, 'lock live           ', pct([avail(x['jb']) - x['o'] for x in S]))
    print(name, 'oracle resume live  ', pct([avail(ojf(x['o'])) - x['o'] for x in S]))
    print(name, 'min(lock, oracle)   ', pct([min(avail(x['jb']), avail(ojf(x['o']))) - x['o'] for x in S]))
D0 = [x for x in B0 if x['jn'] is not None]
print('deleted: any-nonblank found', len(D0), '/', len(B0))
print('deleted: any-nonblank live', pct([avail(x['jn']) - x['o'] for x in D0]))
print('deleted: lock - nonblank frames(ms)', pct([(x['jb'] - x['jn']) * F for x in D0]))
# was the tracker at word i-1 just before the onset (so "next word" would be right)?
# need the tracker loc before each onset: recompute per recording
import collections
cnt = collections.Counter(); cntd = collections.Counter()
for r in RECS:
    words = timing(r); idx = {w[0]: i for i, w in enumerate(words)}
    fr = posts(r); loc, state = follow(r, len(fr), idx)
    for x in R:
        pass
