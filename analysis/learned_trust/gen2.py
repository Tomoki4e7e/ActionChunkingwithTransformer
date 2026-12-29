"""(1) z/<tag>.npz: contact size every plan predicts (Zq: T,50 by plan step, per hand) and the measured one; (2) pseudo/<demo>__<hand><n>__<kind>.npz : demos with the touch of a closed hand removed. part i of n: gen.py i n"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='3'
import sys; from pathlib import Path; import numpy as np,pandas as pd
ME=Path(__file__).resolve().parent; PT=ME.parent/'plan_touch_gap'; I,N=map(int,sys.argv[1:3]); sys.argv=['x']
src=(PT/'plans.py').read_text().split("for s in ('test','eval')")[0].replace('Path(__file__).resolve()',"Path(r'%s')"%(PT/'plans.py')); exec(src)
import torch; torch.set_num_threads(3)
for d in ('z','pseudo','pseudo2'): (ME/d).mkdir(exist_ok=True)
T_={'L':slice(126,216),'R':slice(36,126)}; WI={'L':7,'R':16}; rms=lambda y:np.sqrt((y**2).mean(-1))
def run(S,img,ts): return np.concatenate([(pl(list(S[ts[a:a+64]]),[img(int(t)) for t in ts[a:a+64]])-st['action_mean'])/st['action_std'] for a in range(0,len(ts),64)]).astype(np.float32)
X=lambda S:(pl.empty_pattern.apply(S.astype(np.float64))-st['action_mean'])/st['action_std']
def z(P,x,b): return {f'Zq_{h}':rms(P[...,t]-b[t]).astype(np.float32) for h,t in T_.items()}|{f'zx_{h}':rms(x[:,t]-b[t]).astype(np.float32) for h,t in T_.items()}
jobs=[]
for s in ('test','eval'):
    ca=dict(load_demos(DS,s)); jobs+=[('demo',e,ca[f"{s}/{e['name']}"].astype(np.float32)) for e in demo_episodes(DS,s)]
jobs2=jobs[:]; jobs+=[('real',e,e['S']) for e in real_episodes(str(R/'output/online/eval_m4*'),1)]
c=pd.read_csv(PT/'out/closes.csv'); oc=pd.read_csv(R/'analysis/rl_data_audit/out/closes_all.csv'); oc=oc[oc.n==1].set_index(['run','side']); cf=pd.read_csv(PT/'out/confirm.csv')
jobs+=[('old',r,None) for r in cf[['run','h']].itertuples(index=False)]
for k,e,S in jobs2[I::N]:
    if k=='old':
        f=ME/f'z/old__{e.run}__{e.h}.npz'
        if f.is_file(): continue
        ep=next(real_episodes(str(R/'output/online'/e.run),1)); cl=int(oc.loc[(e.run,e.h)].close); a=max(0,cl-60); ts=np.arange(a,min(len(ep['S']),cl+63)); x=X(ep['S']); np.savez(f,**z(run(ep['S'],ep['img'],ts),x[ts],x[:20].mean(0))); continue
    tag=('demo_c__' if k=='demo' else 'real__')+e['name']; f=ME/f'z/{tag}.npz'; x=X(S); b=x[:20].mean(0)
    if not f.is_file(): np.savez(f,**z(run(S,e['img'],np.arange(len(S))),x,b))
    if k=='demo':
        for r in c[(c.tag==tag)&(c.miss==0)&(c.end-c.close>=35)].itertuples():
            for sc in (0.,.1,.2,.3,.45):
              for kind in ('closed','opens'):
                if kind=='opens' and sc not in (.1,.3): continue
                g=ME/f'pseudo2/{tag}__{r.h}{r.n}__{kind}{sc:g}.npz'
                if g.is_file(): continue
                Q=S.copy(); t=T_[r.h]; b0=S[:20,t].mean(0); Q[r.close:,t]=b0+sc*(S[r.close:,t]-b0)
                if kind=='opens': Q[r.close+14:,t]=b0; Q[r.close+12:,WI[r.h]:WI[r.h]+2]=S[:10,WI[r.h]:WI[r.h]+2].mean(0); Q[r.close+12:r.close+15,WI[r.h]:WI[r.h]+2]*=np.array([[1/3],[2/3],[1]])
                ts=np.arange(r.close,min(r.close+31,len(S))); P=run(Q,e['img'],ts); xq=X(Q); np.savez(g,close=r.close,h=r.h,P=P[...,:18],S=Q[:ts[-1]+1],**z(P,xq[ts],b))
    print(tag,flush=True)
