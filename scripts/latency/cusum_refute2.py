import sys, io, contextlib, numpy as np
D=sys.argv[1]; F=0.04
RECS='001,036,067,078,Ayman_Sowaid_64kbps,Khaalid_Abdullaah_al-Qahtaanee_192kbps,Muhammad_Jibreel_64kbps'.split(',')
for CH in (8,4):
  rows=[]; pause=[]; silmin=0
  for r in RECS:
    sys.argv=['x',D,r,str(CH)]; g={}
    with contextlib.redirect_stdout(io.StringIO()): exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'onsets2.py')).read(), g)
    fr,W,forms,U,avail=g['fr'],g['words'],g['forms'],g['UNITS'],g['avail']
    loc,state=g['loc'],g['state']
    e=g['energy'](r); lo,hi=np.percentile(e,10),np.percentile(e,80); sil=lo+0.2*(hi-lo)
    # all 40ms frames fully silent (4 x 10ms energy below sil), anywhere in the file
    for x in g['R']:
      key=W[x['i']][0]; st=forms[key][1]; tg={U[u] for u in st[:3]}
      i=x['i']; j0=max(0,int((x['o']-0.12)/F))
      p=np.array([sum(fr[j].get(u,0) for u in tg) for j in range(len(fr))])
      # silent frames of the whole file for this target set: false alarm rate per minute of silence
      sf=[j for j in range(len(fr)) if 4*j+8<len(e) and e[4*j:4*j+9].max()<sil]
      jt=next((j for j in range(j0,min(len(fr),j0+50)) if state[j] in('Locked','Tentative') and i<=loc[j]<=i+3),None)
      rows.append((x,p,j0,avail,jt,sf))
  allsil=sum(len(r[5]) for r in rows)
  q0=0.01
  print(f'chunk {CH}: n={len(rows)} silent frame-hypotheses {allsil} ({allsil*F/60:.0f} min)')
  for h in (2.0,4.0,6.0,8.0):
    gL=[];gT=[];fa=0;pre=0
    for x,p,j0,avail,jt,sf in rows:
      S=0;last=-9
      for j in sf:
        if j!=last+1: S=0
        S=max(0,S+np.log((p[j]+1e-3)/(q0+1e-3))); last=j
        if S>h: fa+=1; S=0
      S=0; jc=None
      for j in range(j0,min(len(p),j0+50)):
        S=max(0,S+np.log((p[j]+1e-3)/(q0+1e-3)))
        if S>h: jc=j;break
      if jc is not None and jc*F+0.085 < x['o']+0.02: pre+=1
      if x['jb'] is None or x['pre']: continue
      c=avail(jc) if jc is not None else 9e9
      gL.append(max(0,avail(x['jb'])-c))
      if jt is not None: gT.append(max(0,avail(jt)-c))
    gL=np.array(gL)*1e3; gT=np.array(gT)*1e3
    print(f'  h={h}: alarms in silence {fa} = {fa/(allsil*F/60):.1f}/min; commits with receptive field ending before onset {pre}; gain vs Locked mean {gL.mean():.0f} p90 {np.percentile(gL,90):.0f}; vs first Tentative-or-Locked shown mean {gT.mean():.0f} share>0 {np.mean(gT>0):.2f}')
  sh=[ (avail(x['jb'])-avail(jt))*1e3 for x,p,j0,avail,jt,sf in rows if x['jb'] is not None and jt is not None and not x['pre']]
  print(f'  Locked minus first shown(Tent/Locked): mean {np.mean(sh):.0f} p90 {np.percentile(sh,90):.0f} share>0 {np.mean(np.array(sh)>0):.2f}')
