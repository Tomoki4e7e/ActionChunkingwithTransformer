"""Data gate G1-G4 (README section 1). Usable right regrasps = USE (candidates.csv checked on the sheets). -> out/gate.txt, out/segments.csv, out/plan_vs_record.csv
G4: newest plan of ④ at every 3rd step from the reopening to 3 steps before the re-close; planned hand position (FK) at its own planned close (first width < 25 mm; if none, at the time of the
recorded close) minus the recorded one. Same quantity for the failed (empty) re-closes, because measured poses lag behind plans by a constant part."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import sys; from pathlib import Path
R=Path(__file__).resolve().parents[2]; sys.path[:0]=[str(R/'analysis/real_1224/regrasp')]
from table import *; from regrasp_reach_eval import Planner; import re; ME=Path(__file__).resolve().parent; T4=str(R/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt')
d=pd.read_csv(ME/'out/candidates.csv'); USE=[3,10,12,15,16,18,19,21,22,23,26,27,32,36,37,38,40,41,43]; use=d.loc[USE]
P=lambda S,t: 1000*fk.point('R',S[[t]][:,ARM['R']])[0] if S.ndim==2 else None
def pos(Q): B=[fk.base('R',q)[0] for q in Q]; return np.array([1000*(b[:3,:3]@np.array([.181,0,-.04])+b[:3,3]) for b in B])
pl=Planner(T4,'cuda:0'); c=[f'observed_{i}' for i in range(216)]; rng=np.random.default_rng(0); seg=[]; rows=[]
def boot(x): x=np.asarray(x,float); x=x[~np.isnan(x)]; return f'{x.mean():+.1f} [{np.percentile([rng.choice(x,len(x)).mean() for _ in range(4000)],2.5):+.1f}, {np.percentile([rng.choice(x,len(x)).mean() for _ in range(4000)],97.5):+.1f}] n={len(x)}'
fail=[r for r in pd.read_csv(R/'analysis/real_1224/regrasp/attempts.csv').query("side=='R' and n==1 and label=='empty' and src in ['1224','old']").run]
for run in dict.fromkeys(list(use.run)+fail):
    p=R/'output/online'/run; S=pd.read_csv(p/'inference.csv',usecols=c)[c].to_numpy(); q=closes(S,'R'); u=use[use.run==run]; X=pos(S[[k[0] for k in q]][:,ARM['R']]); first=next(i for i,k in enumerate(q) if k[3]=='empty')
    for i in range(first+1,len(q)):
        t,e,_,lab,nm,_=q[i]; ok=bool(len(u) and t==u.close.iloc[0])
        if not ok and not (lab=='empty' and (not len(u) or t<u.close.iloc[0])): continue
        a=q[i-1][1]
        if ok: seg.append(dict(run=run,pos=float(re.search(r'_([0-9.]+)cm',run).group(1)),new='m4r2_trial' in run,reopen=a,close=t,open=e,dx=X[i][0]-X[first][0],n=i+1,steps=t-a))
        ts=list(range(a,t-2,3))[-16:]
        if not ts: continue
        im=[cv2.cvtColor(cv2.imread(str(p/'inputs'/f'{k:06d}.png')),cv2.COLOR_BGR2RGB) for k in ts]; C=pl([S[k].astype(np.float32) for k in ts],im); g=[]
        for k,ch in zip(ts,C):
            w=np.flatnonzero(ch[:,16]<.025); j=w[0] if len(w) else min(t-k-1,49); g.append(pos(ch[[j]][:,ARM['R']])[0]-X[i])
        g=np.array(g); rows.append(dict(run=run,ok=ok,close=t,dx=g[:,0].mean(),dy=g[:,1].mean(),dz=g[:,2].mean(),last=g[-3:,0].mean()))
s=pd.DataFrame(seg); v=pd.DataFrame(rows); s.to_csv(ME/'out/segments.csv',index=False,float_format='%.4g'); v.to_csv(ME/'out/plan_vs_record.csv',index=False,float_format='%.4g')
o=[s.to_string(),f"G1 right trials {len(s)} (12-24 {s.new.sum()}, earlier {(~s.new).sum()}); after holding out 5: {len(s)-5} (need 15)",f"G2 positions {s.pos.value_counts().to_dict()}",f"G3 re-close at most 5 mm further than the first miss: {(s.dx<=5).sum()}/{len(s)} = {(s.dx<=5).mean():.2f} (need .60); 12-24 {(s[s.new].dx<=5).sum()}/{s.new.sum()}, earlier {(s[~s.new].dx<=5).sum()}/{(~s.new).sum()}"]
for nm,g in (('successful',v[v.ok]),('failed',v[~v.ok])):
    m=g.groupby('run')[['dx','last','dy','dz']].mean(); o.append(f"G4 {nm}: plan minus record along the leg, mm: {boot(m.dx)}; last 3 plans {boot(m['last'])}; sideways {boot(m.dy)}; height {boot(m.dz)}")
o.append('(positive = the recorded close is further BACK than the plan)'); t='\n'.join(o); print(t); (ME/'out/gate.txt').write_text(t+'\n')
