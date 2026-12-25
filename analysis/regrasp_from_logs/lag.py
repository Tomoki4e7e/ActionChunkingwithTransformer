"""Follow-up of G4 (exploratory, after the gate): is 'plan further back than the record' specific to re-closes, and is it time? 12-24 runs only (all by ④, same controller).
For first closes that held / missed, and re-closes that held / missed: plan (own planned close) minus record along the leg (mm), delay of the real close against the planned one (robot steps),
and plan at the SAME time as the real close minus record. Plans of the last 24 steps before the close. -> out/lag.txt"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import sys; from pathlib import Path
R=Path(__file__).resolve().parents[2]; sys.path[:0]=[str(R/'analysis/real_1224/regrasp')]
from table import *; from regrasp_reach_eval import Planner; ME=Path(__file__).resolve().parent
def pos(Q): B=[fk.base('R',q)[0] for q in Q]; return np.array([1000*(b[:3,:3]@np.array([.181,0,-.04])+b[:3,3]) for b in B])
pl=Planner(str(R/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt'),'cuda:0'); c=[f'observed_{i}' for i in range(216)]; rng=np.random.default_rng(0)
u=pd.read_csv(ME/'out/segments.csv'); u=dict(zip(u.run,u.close)); rows=[]
for p in sorted((R/'output/online').glob('eval_m4r2bin_m4r2_trial_*')):
    S=pd.read_csv(p/'inference.csv',usecols=c)[c].to_numpy(); q=closes(S,'R')
    for i,(t,e,_,lab,_,_) in enumerate(q):
        ok=u.get(p.name)==t if i else lab=='grasp'
        if not ok and lab!='empty': continue
        if i and t>u.get(p.name,1e9): continue
        ts=[k for k in range(max(t-24,q[i-1][1] if i else 30),t-2,3)]
        if not ts: continue
        im=[cv2.cvtColor(cv2.imread(str(p/'inputs'/f'{k:06d}.png')),cv2.COLOR_BGR2RGB) for k in ts]; C=pl([S[k].astype(np.float32) for k in ts],im); X=pos(S[[t]][:,ARM['R']])[0]
        for k,ch in zip(ts,C):
            w=np.flatnonzero(ch[:,16]<.025); j=w[0] if len(w) else None; same=pos(ch[[min(t-k-1,49)]][:,ARM['R']])[0]-X
            rows.append(dict(run=p.name,kind=('first ' if i==0 else 're-close ')+('held' if ok else 'missed'),own=np.nan if j is None else pos(ch[[j]][:,ARM['R']])[0][0]-X[0],delay=np.nan if j is None else t-k-1-j,same=same[0],noplan=j is None))
d=pd.DataFrame(rows); d.to_csv(ME/'out/lag.csv',index=False,float_format='%.4g'); o=[]
for k,g in d.groupby('kind'):
    m=g.groupby('run')[['own','delay','same','noplan']].mean()
    f=lambda x:(lambda x:f'{x.mean():+.1f} [{np.percentile([rng.choice(x,len(x)).mean() for _ in range(4000)],2.5):+.1f}, {np.percentile([rng.choice(x,len(x)).mean() for _ in range(4000)],97.5):+.1f}]')(x.dropna().to_numpy())
    o.append(f'{k}: {len(m)} runs; plan at its own close minus record {f(m.own)} mm; real close later than planned by {f(m.delay)} steps; plan at the time of the real close minus record {f(m.same)} mm; plans without a close {m.noplan.mean():.2f}')
s=pd.read_csv(ME/'out/plan_vs_record.csv'); 
for nm,a in (('12-24',s[s.ok&s.run.str.contains('m4r2_trial')]),('earlier',s[s.ok&~s.run.str.contains('m4r2_trial')])): o.append(f'G4 by period, successful {nm}: {a.dx.mean():+.1f} mm, n {len(a)}, recorded further back than planned in {(a.dx>0).sum()}')
t='\n'.join(o); print(t); (ME/'out/lag.txt').write_text(t+'\n')
