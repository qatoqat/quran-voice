import sys
src = open(sys.argv.pop(1) + '/onsets2.py').read()
exec(src)
B1 = [x for x in R if x['jb'] is not None and not x['pre'] and x['ja'] is not None]
B0 = [x for x in R if x['jb'] is not None and not x['pre'] and x['ja'] is None]
print(' lock live - onset, first unit emitted (P>=.5)     ', pct([avail(x['jb']) - x['o'] for x in B1]))
print(' lock live - onset, first unit NOT emitted         ', pct([avail(x['jb']) - x['o'] for x in B0]))
late = [x for x in B1 if (x['jb'] - x['ja']) * F >= 0.16]
print(f' locks >=160 ms after the first-unit spike: {len(late)}/{len(B1)}; their extra', pct([(x['jb'] - x['ja']) * F for x in late]) if late else '')
