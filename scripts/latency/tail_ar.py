import sys, io, contextlib
D=sys.argv[1]; recs=sys.argv[2]
res={}
for c in (8,4):
    sys.argv=['x',D,recs,str(c)]
    g={}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'onsets2.py')).read(), g)
    res[c]={round(x['o'],2):x for x in g['R']}
F=0.04
ks=sorted(set(res[8])&set(res[4]))
import numpy as np
def d(x,k='ja'): return None if x[k] is None else x[k]*F-x['o']
both=[(d(res[8][o]),d(res[4][o]),d(res[8][o],'jn'),d(res[4][o],'jn')) for o in ks]
print('n onsets',len(ks))
for thr in (0.2,0.3):
  late8=[b for b in both if b[0] is not None and b[0]>thr]
  print(f'c8 first-unit late>{thr}:',len(late8),' of which c4 also late:',sum(1 for b in late8 if b[1] is None or b[1]>thr),' c4 on time:',sum(1 for b in late8 if b[1] is not None and b[1]<=thr))
  print(f'   c8 late but any-nonblank on time(<= {thr}):',sum(1 for b in late8 if b[2] is not None and b[2]<=thr))
dl8=[b for b in both if b[0] is None]; print('c8 deleted',len(dl8),' c4 also deleted',sum(1 for b in dl8 if b[1] is None))
v=np.array([b[0] for b in both if b[0] is not None])
print('c8 first-unit spike delay mean %.0f median %.0f; trimmed (<=0.2) mean %.0f; share >0.2 %.2f contribution to mean %.0f ms'%(v.mean()*1e3,np.median(v)*1e3,v[v<=0.2].mean()*1e3,(v>0.2).mean(),(v.mean()-v[v<=0.2].mean())*1e3))
v4=np.array([b[1] for b in both if b[1] is not None]); print('c4 mean %.0f median %.0f p90 %.0f'%(v4.mean()*1e3,np.median(v4)*1e3,np.percentile(v4,90)*1e3))
vn=np.array([b[2] for b in both if b[2] is not None]); print('c8 any-nonblank mean %.0f p90 %.0f'%(vn.mean()*1e3,np.percentile(vn,90)*1e3))
