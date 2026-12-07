import sys, io, contextlib, numpy as np
D=sys.argv[1]; F=0.04
RECS='001,036,067,078,Ayman_Sowaid_64kbps,Khaalid_Abdullaah_al-Qahtaanee_192kbps,Muhammad_Jibreel_64kbps'.split(',')
for CH in (8,4):
  rows=[]; pause=[]
  for r in RECS:
    sys.argv=['x',D,r,str(CH)]; g={}
    with contextlib.redirect_stdout(io.StringIO()): exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'onsets2.py')).read(), g)
    fr,W,forms,U,avail=g['fr'],g['words'],g['forms'],g['UNITS'],g['avail']
    for x in g['R']:
      key=W[x['i']][0]; st=forms[key][1]
      tg={U[u] for u in st[:3]}
      j0=max(0,int((x['o']-0.12)/F))
      p=np.array([sum(fr[j].get(u,0) for u in tg) for j in range(len(fr))])
      # pause frames: the 200 ms before the onset window (inside >=250 ms silence)
      pre=p[max(0,j0-5):j0]
      pause.extend(pre.tolist())
      rows.append((x,p,j0,avail))
  pause=np.array(pause); q0=max(np.mean(pause),1e-3)
  print(f'chunk {CH}: onsets {len(rows)}, pause frames {len(pause)}, target mass in pause: mean {pause.mean():.3f} p90 {np.percentile(pause,90):.3f} p99 {np.percentile(pause,99):.3f} max {pause.max():.3f}')
  for h in (1.0,2.0,3.0,4.0):
    gains=[];gd=[];fa=0;early=0;n=0;nd=0;hit_d=0
    for x,p,j0,avail in rows:
      # false alarms in pause frames before onset
      S=0
      for j in range(max(0,j0-5),j0):
        S=max(0,S+np.log((p[j]+1e-3)/(q0+1e-3)))
        if S>h: fa+=1;break
      S=0; jc=None
      for j in range(j0,min(len(p),j0+50)):
        S=max(0,S+np.log((p[j]+1e-3)/(q0+1e-3)))
        if S>h: jc=j;break
      if x['jb'] is None or x['pre']: continue
      n+=1
      base=avail(x['jb'])
      new=min(base, avail(jc)) if jc is not None else base
      gains.append(base-new)
      if x['ja'] is None:
        nd+=1; gd.append(base-new); hit_d+= jc is not None and avail(jc)<base
    g_=np.array(gains)*1000; gd=np.array(gd)*1000
    print(f'  h={h}: pre-onset alarms {fa}/{len(rows)}; gain all n={n} mean {g_.mean():.0f} p50 {np.median(g_):.0f} p90 {np.percentile(g_,90):.0f} share>0 {np.mean(g_>0):.2f}; deleted-first n={nd} improved {hit_d} mean gain {gd.mean():.0f}')
  # tail: new lock latency distribution with h=2
  # deleted subset: does target mass exist at all?
  mx=[];
  for x,p,j0,avail in rows:
    if x['ja'] is None and x['jb'] is not None and not x['pre']:
      w=p[j0:x['jb']+1]; mx.append(w.max() if len(w) else 0)
  mx=np.array(mx); print(f'  deleted-first: max target mass before lock: p10 {np.percentile(mx,10):.2f} p50 {np.median(mx):.2f} p90 {np.percentile(mx,90):.2f}; <0.05: {np.sum(mx<0.05)}/{len(mx)}')
