"""live.Bank with the v2 rules: candidates without the average, least-out-of-support fallback, exact coherence term with the successor of the candidate chosen before"""
from live import *
import live as L
from v2 import *
from rules_v2 import rules as _r
def testset(): a,b=_r(); return a+b
class Models2(Models):
    def net(s,cfg,k):
        if (cfg,k) not in s.c: old=L.MD; L.MD=path('models',cfg).parent; r=super().net(cfg,k); L.MD=old; return r
        return s.c[cfg,k]
class Bank2(Bank):
    def __init__(s,M,rules,fold,base,past):
        super().__init__(M,['avg' if '|' in r else r for r in rules],fold,base,past); s.rules=rules; B=len(rules); g={}
        s.cfg=Cfg([r if '|' in r else 'GREEDY|0|0|1' for r in rules]); s.fix=np.array([-1 if '|' in r else NAMES.index(r) for r in rules]); s.succ=np.full((B,18),np.nan); s.los=np.array([n=='LOS' for n in s.cfg.name]); s.rng=np.random.default_rng(7)
        for b,(r,k) in enumerate(zip(rules,s.fold)):
            if '|' in r and s.cfg.name[b][:2] in('R1','R2','SU'): g.setdefault((s.cfg.name[b],int(s.cfg.seed[b]),k),[]).append(b)
        s.groups={q:np.array(v) for q,v in g.items()}; s.rnd=np.array([n=='RND' for n in s.cfg.name])
    @torch.no_grad()
    def step(s,i,S,F,P):
        S=np.asarray(S,np.float64); n=len(i); ti=torch.as_tensor(i,device=D); t=s.t[i]; s.ring[ti,torch.as_tensor(t%50,device=D)]=torch.as_tensor(P,dtype=torch.float32,device=D); T_=torch.as_tensor(t,device=D); K=torch.full((n,6,H,18),float('nan'),device=D)
        for h in range(H):
            a=torch.arange(50-h,device=D); x=s.ring[ti[:,None],(T_[:,None]-a)%50,a+h]; ok=(a[None]<=T_[:,None]); N=ok.sum(1); w=torch.where(ok,torch.exp(-.01*(N[:,None]-1-a)),0.); K[:,0,h]=(x*w[...,None]).sum(1)/w.sum(1)[:,None]
            for k,(lo,hi) in enumerate(BANDS.values(),1): m=ok[:,lo:hi].float(); c=m.sum(1); K[:,k,h]=torch.where(c[:,None]>0,(x[:,lo:hi]*m[...,None]).sum(1)/c.clamp_min(1)[:,None],float('nan'))
        s.t[i]+=1; K=K.cpu().numpy(); cok=np.isfinite(K[...,0]).all(2); act=np.nan_to_num(action(K,S)); At=torch.as_tensor(np.concatenate([np.clip((act[...,:42]-s.M.am)/s.M.asd,-8,8),act[...,42:]*2-1],-1).astype(np.float32),device=D)
        tn=np.zeros((n,10),np.float32); fi=s.fold[i]; sc=np.zeros((n,6))
        for k in np.unique(fi): j=fi==k; tn[j]=s.tnum(S[j],s.basep[i][j],k)
        s.nh[i]=np.concatenate([tn[:,None],s.nh[i][:,:-1]],1); s.ref[i]+=(tn-s.ref[i])/20; w_=s.nh[i]; rf=s.ref[i]; hist=np.concatenate([w_[:,l]-rf for l in LAGS]+[w_.mean(1)-rf,w_.max(1)-rf,w_.min(1)-rf,tn-rf],1); where={b:j for j,b in enumerate(i)}; X={}
        def inp(k,v):
            if (k,v) not in X: f=s.M.feat[k]; m,sd=f.sc[v]; X[k,v]=torch.as_tensor(np.clip((np.concatenate([f.enc(F,'F'),S[:,:18],S[:,18:36]-s.base[i][:,18:36],tn]+([hist] if v=='B' else []),1)-m)/sd,-6,6).astype(np.float32),device=D)
            return X[k,v]
        for k in np.unique(fi):
            (B_,),_,lim=s.M.net('BEH',k); y=B_(inp(k,'A')[None])[0]; mu,ls=y[:,:42],y[:,42:84].clamp(-4,2); d=((At[...,:42]-mu[:,None])**2*torch.exp(-2*ls)[:,None]).mean(-1)/lim; g=At[...,42:]; lp=torch.where(g>0,torch.nn.functional.logsigmoid(y[:,None,84:]),torch.nn.functional.logsigmoid(-y[:,None,84:])).amin(-1).exp(); j=fi==k; sc[j]=oos(d.cpu().numpy(),lp.cpu().numpy())[j]
        q=np.where(s.rnd[i][:,None],s.rng.random((n,6)),0.)
        for (c,sd,k),bs in s.groups.items():
            j=np.array([where[b] for b in bs if b in where],int)
            if len(j): Q,v,_=s.M.net(c,k*3+sd); x=torch.cat([inp(k,v)[j][:,None].expand(-1,6,-1),At[j]],-1).reshape(1,len(j)*6,-1); q[j]=torch.stack([z(x)[0,:,0] for z in Q]).amin(0).view(-1,6).cpu().numpy()
        c=s.cfg; x=((K[:,:,0]-s.succ[i][:,None])/SDA)**2; co=np.where(c.arm[i][:,None]==1,x[...,ARMS].sum(-1),x.sum(-1)); co=np.nan_to_num(np.where(np.isfinite(s.succ[i][:,:1]),co,0.),nan=1e6)
        ch,_=pick(q,c.lam[i][:,None]*co,cok,np.where(s.los[i][:,None],sc+1e3,sc),c.keep[i],c.mask[i]); f=s.fix[i]; r=np.arange(n); f_=np.where((f>=0)&~cok[r,np.maximum(f,0)],0,f); ch=np.where(f>=0,f_,ch); s.succ[i]=K[r,ch,1]
        for b,z in zip(i,ch): s.pick[b].append(int(z))
        return K[r,ch,0].astype(np.float64),ch
Models,Bank=Models2,Bank2
