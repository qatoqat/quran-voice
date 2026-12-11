import sys
exec(open(sys.argv.pop(1) + '/onsets2.py').read())
B = [x for x in R if x['jb'] is not None and not x['pre']]
B1 = [x for x in B if x['ja'] is not None]; B0 = [x for x in B if x['ja'] is None]
def oracle(x, d):  # event-driven lock at frame containing onset+d, still chunk-gated; never later than actual
    je = int((x['o'] + d) / F)
    return min(avail(je), avail(x['jb'])) - x['o']
for d in (0.03, 0.06):
    print(f'-- event delay {d*1000:.0f} ms, chunk-gated oracle')
    print(' deleted: actual', pct([avail(x['jb']) - x['o'] for x in B0]))
    print(' deleted: oracle', pct([oracle(x, d) for x in B0]))
    print(' emitted: actual', pct([avail(x['jb']) - x['o'] for x in B1]))
    print(' emitted: oracle', pct([oracle(x, d) for x in B1]))
    g0 = np.mean([avail(x['jb']) - x['o'] - oracle(x, d) for x in B0])
    print(f' mean gain over all {len(B)} onsets if only deleted fixed: {g0*len(B0)/len(B)*1000:.0f} ms; deleted-only mean gain {g0*1000:.0f}')
    print(' async (no chunk gate) deleted oracle', pct([min(x['o']+d+0.015, avail(x['jb'])) - x['o'] for x in B0]))
