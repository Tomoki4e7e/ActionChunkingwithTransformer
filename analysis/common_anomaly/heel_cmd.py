"""heel: does the command run ahead of the hand, and does the newest plan lift? + times of the events -> out/heel.txt"""
import sys; from pathlib import Path; OWN=Path(__file__).resolve().parent; R=OWN.parents[1]; sys.path[:0]=[str(R/'analysis/real_1224/ensemble_cause')]
import numpy as np,pandas as pd; from common import pos
V=pd.read_csv(OWN/'out/events.csv'); H=pd.read_csv(OWN/'out/holds.csv').set_index('run'); at=pd.read_csv(R/'analysis/real_1224/regrasp/attempts.csv'); out=[]; say=lambda s:(print(s),out.append(s))
for k,g in V.groupby('kind'): say(f'{k}: n {len(g)}, runs {g.run.nunique()}, step median {g.t.median():.0f} ({g.t.min()}-{g.t.max()}), outcome {g.outcome.value_counts().to_dict()}')
ev=set(V.run); N=[r for r in H.index if H.outcome[r]=='dressed' and H.L[r]=='grasp' and H.R[r]=='grasp' and r not in ev and H.held[r]<=200]
def hands(r):
    d=pd.read_csv(R/'output/online'/r/'inference.csv',usecols=[f'observed_{i}' for i in range(18)]+[f'predicted_{i}' for i in range(18)]); f=lambda p,a,s:pos(d[[f'{p}_{i}' for i in range(a,a+7)]].to_numpy(),s); return (f('observed',0,'L')+f('observed',9,'R'))/2,(f('predicted',0,'L')+f('predicted',9,'R'))/2
def row(r,a,b): h,c=hands(r); b=min(b,len(h)-1); return np.linalg.norm(c[a:b]-h[a:b],axis=1).mean(),(c[a:b,2]-h[a:b,2]).mean(),h[b,2]-h[a,2]
q=[row(e.run,e.t+20,min(e.t+150,e.end)) for e in V[V.kind=='heel'].itertuples()]; n=[row(r,int(H.s[r])+30,int(H.s[r]+H.held[r])) for r in N]
say(f'command - hand (mean of both hands), mm: heel {np.mean(q,0).round(1)} per run {[round(x[0],1) for x in q]} | normal pull {np.mean(n,0).round(1)}  [distance, height, height gained in the window]')
def plan(r,a,b):
    f=R/f'analysis/real_1224/ensemble_cause/out/{r}.npz'; f=f if f.is_file() else R/f'analysis/jepa_rereach/cache/{r}.npz'
    if not f.is_file(): return None
    C=np.load(f)['C'][a:b].astype(float); z=(pos(C[...,:7],'L')+pos(C[...,9:16],'R'))[...,2]/2; h,_=hands(r); op=(C[:,:,[7,16]].max(2)>.035).any(1).mean(); return (z[:,-1]-z[:,0]).mean(),(z.max(1)-z[:,0]).mean(),np.mean([h[min(t+49,len(h)-1),2]-h[t,2] for t in range(a,b)]),op
for e in V[V.kind.str.startswith('heel')].itertuples():
    p=plan(e.run,e.t+20,min(e.t+400,e.end)); say(f'  {e.run}: '+('no plans of this model' if p is None else 'newest plan: height at the end %+.0f, highest %+.0f mm; the hand really gained %+.0f mm in 49 steps; plans that open a gripper %.0f%%'%(p[0],p[1],p[2],100*p[3])))
p=[plan(r,int(H.s[r])+30,int(H.s[r]+H.held[r])-50) for r in N if (R/f'analysis/real_1224/ensemble_cause/out/{r}.npz').is_file() and H.held[r]>90]; say(f'normal pull, same model, {len(p)} runs: height at the end {np.mean([x[0] for x in p]):+.0f}, highest {np.mean([x[1] for x in p]):+.0f}, really gained {np.mean([x[2] for x in p]):+.0f} mm')
(OWN/'out/heel.txt').write_text('\n'.join(out)+'\n')
