import sys, collections
sys.argv=['x','.', '001,036,067,078,Ayman_Sowaid_64kbps,Khaalid_Abdullaah_al-Qahtaanee_192kbps,Muhammad_Jibreel_64kbps','8']
src=open('onsets2.py').read().split("print(f'chunk {CHUNK}")[0]
src=src.replace("R.append(dict(o=o, T=T, ja=ja, jn=jn, jb=jb, pre=pre, i=i, tc=tc, cpre=cpre))",
 "R.append(dict(o=o, T=T, ja=ja, jn=jn, jb=jb, pre=pre, i=i, tc=tc, cpre=cpre, r=r, cand=cand, fr=fr, j0=j0))")
exec(src)
miss=[x for x in R if x['ja'] is None]
print('total',len(R),'missed',len(miss))
cls=collections.Counter(); comp=collections.Counter(); rows=[]
BURST={'q','k','t','b','d','T','D','kh','S','s','sh','f','th','dh','z','H','h','j','g','E'}
for x in miss:
    fr=x['fr']; j0=x['j0']; cand=x['cand']
    win=range(j0, min(len(fr), j0+12))
    best=max((fr[j].get(u,0) for j in win for u in cand), default=0)
    # strongest non-blank unit in first 12 frames
    nb=max(((v,u,j) for j in win for u,v in fr[j].items() if u!='_'), default=(0,'-',0))
    fu=sorted(cand)[-1] if len(cand)>1 else next(iter(cand))
    isb=any(u in BURST for u in cand)
    rows.append((x['r'][:6],round(x['o'],2),'/'.join(sorted(cand)),round(best,2),nb[1],round(nb[0],2),(nb[2]-j0)*40-120, None if x['jb'] is None else round(x['jb']*0.04-x['o'],2)))
    cls['burst/fric' if isb else 'son/glottal']+=1
for r in rows: print(r)
print(cls)
