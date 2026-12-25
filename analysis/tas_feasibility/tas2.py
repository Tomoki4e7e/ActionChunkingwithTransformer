import sys,json; from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'arm_hold_on_miss'))
from common import *
import torch, torch.nn as nn, torch.nn.functional as F; torch.set_num_threads(4)
from regrasp_reach_eval import real_episodes; from tactile_empty_pattern import EmptyPattern
ME=Path(__file__).resolve().parent/'out'; AGES=np.arange(0,30,2); PAT=EmptyPattern(ROOT/'log/tactile_empty_pattern/both.npz')
AST=np.load(ROOT/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/dataset_stats.npz')['action_std'][:18].astype(float); AR=np.r_[0:7,9:16]
def feat(S):
    X=PAT.apply(S.astype(np.float64)); b=X[:5,18:].mean(0); return np.c_[X[:,:18],(X[:,18:36]-b[:18]),(X[:,36:]-b[18:])/1000]
def cand(plan,t): return np.stack([plan[t-a][a] for a in AGES])          # (15,18)
demo=[]; info=[]
for i,f in enumerate(sorted((OUT/'plans').glob('demo_*.npz'))):
    z=np.load(f); S=z['S']; X=feat(S); P={int(t):p for t,p in zip(z['t'],z['p4'].astype(float))}
    for t in range(28,int(z['t'][-1])+1,2): demo.append((X[t],cand(P,t),S[t+1,:18].astype(float),S[t,:18].astype(float),i,S[min(t+20,len(S)-1),:18].astype(float)))
fx,c,y,x0,ep,fut=[np.array(v) for v in zip(*demo)]; print('demo steps',len(fx),'episodes',ep.max()+1)
err=np.abs(c-y[:,None])/AST; cost=err.mean(-1); best=cost.argmin(1); arm=np.rad2deg(np.abs(c-y[:,None])[...,AR]).mean(-1)
print('share of steps in which each age is closest to the demo:',dict(zip(AGES.tolist(),np.bincount(best,minlength=15).__truediv__(len(best)).round(2))))
def lead(a,x,fu):
    d=(fu-x)[:,AR]; n=np.linalg.norm(d,axis=1); m=np.rad2deg(n)/np.sqrt(14)>=1.5; return np.median(np.rad2deg(((a-x)[:,AR]*d).sum(1)[m]/n[m]))
w=np.exp(-.01*np.arange(15))[::-1]; ens=(c*w[None,:,None]).sum(1)/w.sum()
print('lead along the coming demo motion (deg): demo step',lead(y,x0,fut).round(2),'newest',lead(c[:,0],x0,fut).round(2),'ensemble',lead(ens,x0,fut).round(2),'age 28',lead(c[:,-1],x0,fut).round(2),'one-step oracle',lead(c[np.arange(len(c)),best],x0,fut).round(2))
# ---- real closes
C=closes(); real={}
for r in C.run.unique():
    S=next(real_episodes(str(ONLINE/f'eval_{r}'),1))['S']; z=np.load(OUT/f'dense_m4/{r}.npz'); real[r]=(S,feat(S),{int(t):p.astype(float) for t,p in zip(z['t'],z['p'])})
def seq(r,a,b):
    S,X,P=real[r]; ts=[t for t in range(a,b) if all((t-g) in P for g in AGES)]; return ts,X[ts],np.array([cand(P,t) for t in ts])
m=[]
for r in C.itertuples():
    lim=min(60,int(r.held) if r.open>0 else r.T-r.close-1); ts,X,K=seq(r.run,r.close-45,r.close+min(lim,21)); ts=np.array(ts); wd=K[...,W[r.side]]; k=ts-r.close
    m.append((r.label,(wd[(k>=3)]>.035).any(),((wd[(k>=3)]>.035).any(1)).mean(),(wd[(k>=-3)&(k<=3)]<.025).any(),(wd[k>=3,0]>.035).any()))
m=pd.DataFrame(m,columns=['label','some_open_20','share_steps_some_open','some_closed_at_close','newest_open']); print(m.groupby('label').mean().round(2).to_string())
# ---- selector
mu,sd=fx.mean(0),fx.std(0)+1e-6; cm,cs=c.reshape(-1,18).mean(0),c.reshape(-1,18).std(0)
T=lambda v:torch.as_tensor(v,dtype=torch.float32)
class Sel(nn.Module):
    def __init__(s):
        super().__init__(); f=lambda i:nn.Sequential(nn.Linear(i,256),nn.ReLU(),nn.Dropout(.1),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,64)); s.q,s.k,s.tau=f(216+15*18),f(18),.1
    def forward(s,x,c): return (F.normalize(s.q(torch.cat([x,c.flatten(1)],1)),dim=-1)[:,None]*F.normalize(s.k(c),dim=-1)).sum(-1)/s.tau
nx=lambda v:T(np.clip((v-mu)/sd,-8,8)); nc=lambda v:T((v-cm)/cs)
names=[f.stem for f in sorted((OUT/'plans').glob('demo_*.npz'))]
lag=[e.split('__')[1] for e in names if e.startswith('demo_test')][::3]; HOLD=np.array([i for i,n in enumerate(names) if n.startswith('demo_test') and n.split('__')[1] in lag]); print('held out',len(HOLD))
lab=torch.softmax(-T(cost)/T(cost).std(1,keepdim=True).clamp_min(1e-3),1); rows=[]
for seed in range(3):
    torch.manual_seed(seed); g=np.random.default_rng(seed); rest=np.setdiff1d(np.arange(ep.max()+1),HOLD); va=np.isin(ep,g.permutation(rest)[:6]); te=np.isin(ep,HOLD); tr=np.flatnonzero(~va&~te); net=Sel(); opt=torch.optim.AdamW(net.parameters(),3e-4,weight_decay=1e-3); A,B=nx(fx),nc(c); bst=(9e9,None)
    for e in range(150):
        net.train()
        for b in np.array_split(g.permutation(tr),len(tr)//128+1): l=-(lab[b]*F.log_softmax(net(A[b],B[b]),1)).sum(1).mean(); opt.zero_grad(); l.backward(); opt.step()
        net.eval()
        with torch.no_grad(): v=float(-(lab[va]*F.log_softmax(net(A[va],B[va]),1)).sum(1).mean())
        if e-(bst[2] if len(bst)>2 else 0)>20: break
        if v<bst[0]: bst=(v,{k:q.clone() for k,q in net.state_dict().items()},e)
    net.load_state_dict(bst[1])
    with torch.no_grad(): pick=net(A[te],B[te]).argmax(1).numpy()
    torch.save(dict(net=net.state_dict(),mu=mu,sd=sd,cm=cm,cs=cs),ME/f'sel{seed}.pt'); n=te.nonzero()[0]; print(f'seed {seed} epoch {bst[2]} val loss {bst[0]:.3f} (uniform {np.log(15):.3f}); val cost picked {cost[n,pick].mean():.3f} newest {cost[n,0].mean():.3f} ensemble {(np.abs(ens-y)/AST).mean(1)[n].mean():.3f} oracle {cost[n].min(1).mean():.3f}; mean age {AGES[pick].mean():.1f}; lead {lead(c[n,pick],x0[n],fut[n]):.2f} vs ensemble {lead(ens[n],x0[n],fut[n]):.2f}')
    for r in C.itertuples():
        lim=min(60,int(r.held) if r.open>0 else r.T-r.close-1); ts,X,K=seq(r.run,r.close-45,r.close+max(lim,16))
        with torch.no_grad(): a=net(nx(X),nc(K)).argmax(1).numpy()
        k=np.array(ts)-r.close; wd=K[np.arange(len(K)),a,W[r.side]]; cl=k[wd<.025]; op=k[(wd>.035)&(k>=3)&(k<lim)]
        rows.append(dict(seed=seed,label=r.label,side=r.side,run=r.run,close=cl[0] if len(cl) else 99,open=op[0] if len(op) else -1,age=AGES[a[(k>=3)]].mean()))
d=pd.DataFrame(rows); d.to_csv(ME/'real2.csv',index=False)
print(d.groupby(['label','seed']).apply(lambda x:pd.Series(dict(n=len(x),closed_in_time=(x.close<=5).sum(),close_median=x.close.median(),opens20=((x.open>=0)&(x.open<=20)).sum(),opens=(x.open>=0).sum(),mean_age=x.age.mean()))).round(1).to_string())
