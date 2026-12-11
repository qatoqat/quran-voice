import sys, io, contextlib
D=sys.argv[1]; F=0.04
out=[]
for r in sys.argv[2].split(','):
    sys.argv=['x',D,r,'8']; g={}
    with contextlib.redirect_stdout(io.StringIO()): exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'onsets2.py')).read(), g)
    W=g['words']
    for x in g['R']:
        if x['ja'] is None: continue
        dl=x['ja']*F-x['o']
        if dl>0.2:
            i=x['i']; T=W[i][1]
            nxt=[w[1]-T for w in W[i+1:i+4] if w[1]<1e8]
            out.append((r,round(dl,2),round(x['ja']*F-(T-0.24),2),[round(v,2) for v in nxt], None if x['jn'] is None else round(x['jn']*F-x['o'],2)))
for o in out: print(o)
