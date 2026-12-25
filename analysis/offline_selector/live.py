"""Selectors running step by step inside simulations: many rollouts at once. Bank.step(rolls, S, F, P) -> commands (B,18), choices (B,)."""
from data import *
import torch; from train import Net, D, MD
class Models:
    def __init__(s): s.feat=torch.load(OUT/'feat.pt',weights_only=False); z=np.load(OUT/'norm.npz'); s.am,s.asd=z['am'],z['asd']; s.c={}
    def net(s,cfg,k):
        """k = index in the 15 stacked nets (fold*3+seed) or the fold for BEH"""
        if (cfg,k) not in s.c:
            z=torch.load(MD/f'{cfg}.pt',weights_only=False); sd=z['net'] if cfg=='BEH' else z['Q']; out=[]
            for q in ([''] if cfg=='BEH' else [f'{i}.' for i in range(z['n'])]):
                w={n[len(q):]:v[k:k+1] for n,v in sd.items() if n.startswith(q)}; i,o=w['a.w'].shape[1],w['c.w'].shape[2]; n=Net(1,i,o).to(D); n.load_state_dict(w); out.append(n.eval())
            s.c[cfg,k]=(out,z.get('v','A'),float(z['lim'][k]) if cfg=='BEH' else z.get('low',False))
        return s.c[cfg,k]
class Bank:
    """rules: list of 'avg' | 'a0' | '<cfg>|<seed>|<mask 0/1>'; folds: evaluating fold; base: (B,216) mean of the first 5 states; past: list of recorded states before the start"""
    def __init__(s,M,rules,fold,base,past):
        s.M,s.rules,s.fold=M,rules,np.asarray(fold); B=len(rules); s.base=np.asarray(base,np.float64); s.basep=PAT.apply(s.base); s.ring=torch.zeros(B,50,50,18,device=D); s.t=np.zeros(B,int); s.pick=[[] for _ in rules]; s.ref=np.zeros((B,10),np.float32); s.nh=np.zeros((B,11,10),np.float32); g={}
        cache={}
        for b,(p,k) in enumerate(zip(past,s.fold)):
            key=(id(p),k)
            if key not in cache:
                n=s.tnum(np.asarray(p,np.float64),np.repeat(s.basep[b][None],len(p),0),k); m=n[0]
                for x in n: m=m+(x-m)/20
                h=n[-11:][::-1]; cache[key]=(m,np.concatenate([h,np.repeat(h[-1:],11-len(h),0)]))
            s.ref[b],s.nh[b]=cache[key]
        for b,(r,k) in enumerate(zip(rules,s.fold)):
            if '|' in r: c,sd,m=r.split('|'); g.setdefault((c,int(sd),int(m),k),[]).append(b)
        s.groups={q:np.array(v) for q,v in g.items()}
    def tnum(s,S,bp,k):
        X=PAT.apply(S); f=s.M.feat[k]; o=[]
        for h in 'LR': t=(X[:,TAC[h]]-bp[:,TAC[h]]).astype(np.float32)/1000; o.append(np.c_[np.log1p(np.linalg.norm(t,axis=1)),t@f.p[h].T/5])
        return np.concatenate(o,1)
    @torch.no_grad()
    def step(s,i,S,F,P):
        """i: indices of the rollouts that move now; S (n,216), F (n,3,512) numpy, P (n,50,18) numpy"""
        S=np.asarray(S,np.float64); n=len(i); ti=torch.as_tensor(i,device=D); t=s.t[i]; s.ring[ti,torch.as_tensor(t%50,device=D)]=torch.as_tensor(P,dtype=torch.float32,device=D); T_=torch.as_tensor(t,device=D); K=torch.full((n,6,H,18),float('nan'),device=D)
        for h in range(H):
            a=torch.arange(50-h,device=D); x=s.ring[ti[:,None],(T_[:,None]-a)%50,a+h]; ok=(a[None]<=T_[:,None]); N=ok.sum(1); w=torch.where(ok,torch.exp(-.01*(N[:,None]-1-a)),0.); K[:,0,h]=(x*w[...,None]).sum(1)/w.sum(1)[:,None]
            for k,(lo,hi) in enumerate(BANDS.values(),1): m=ok[:,lo:hi].float(); c=m.sum(1); K[:,k,h]=torch.where(c[:,None]>0,(x[:,lo:hi]*m[...,None]).sum(1)/c.clamp_min(1)[:,None],float('nan'))
        s.t[i]+=1; K=K.cpu().numpy(); cok=np.isfinite(K[...,0]).all(2); act=action(K,S); act=np.nan_to_num(act); A=np.concatenate([np.clip((act[...,:42]-s.M.am)/s.M.asd,-8,8),act[...,42:]*2-1],-1).astype(np.float32); ch=np.array([NAMES.index(s.rules[b]) if s.rules[b] in NAMES else 0 for b in i])
        tn=np.zeros((n,10),np.float32); fi=s.fold[i]
        for k in np.unique(fi): j=fi==k; tn[j]=s.tnum(S[j],s.basep[i][j],k)
        s.nh[i]=np.concatenate([tn[:,None],s.nh[i][:,:-1]],1); s.ref[i]+=(tn-s.ref[i])/20; w_=s.nh[i]; rf=s.ref[i]; hist=np.concatenate([w_[:,l]-rf for l in LAGS]+[w_.mean(1)-rf,w_.max(1)-rf,w_.min(1)-rf,tn-rf],1); where={b:j for j,b in enumerate(i)}; X={}
        def inp(k,v):
            if (k,v) not in X: f=s.M.feat[k]; m,sd=f.sc[v]; X[k,v]=torch.as_tensor(np.clip((np.concatenate([f.enc(F,'F'),S[:,:18],S[:,18:36]-s.base[i][:,18:36],tn]+([hist] if v=='B' else []),1)-m)/sd,-6,6).astype(np.float32),device=D)
            return X[k,v]
        At=torch.as_tensor(A,device=D); Al=torch.as_tensor(low(act),device=D); sup={}
        for (c,sd,m,k),bs in s.groups.items():
            j=np.array([where[b] for b in bs if b in where],int)
            if not len(j): continue
            Q,v,lw=s.M.net(c,k*3+sd); x=torch.cat([inp(k,v)[j][:,None].expand(-1,6,-1),(Al if lw else At)[j]],-1).reshape(1,len(j)*6,-1); q=torch.stack([z(x)[0,:,0] for z in Q]).amin(0).view(-1,6).cpu().numpy(); ok=cok[j]
            if m:
                if k not in sup:
                    (B_,),_,lim=s.M.net('BEH',k); y=B_(inp(k,'A')[None])[0]; mu,ls=y[:,:42],y[:,42:84].clamp(-4,2); d=((At[...,:42]-mu[:,None])**2*torch.exp(-2*ls)[:,None]).mean(-1); g=At[...,42:]; lp=torch.where(g>0,torch.nn.functional.logsigmoid(y[:,None,84:]),torch.nn.functional.logsigmoid(-y[:,None,84:])).amin(-1).exp(); sup[k]=((d<=lim)&(lp>=.01)).cpu().numpy()
                ok=ok&sup[k][j]
            ch[j]=np.where(ok.any(1),np.where(ok,q,-1e9).argmax(1),0)
        for b,x in zip(i,ch): s.pick[b].append(int(x))
        return K[np.arange(n),ch,0].astype(np.float64),ch
def testset(): return ['avg','a0']+[f'{c}|{s}|{m}' for c,ms in (('R1-IQL-A',(1,0)),('R1-IQL-B',(1,0)),('R1-MC-B',(1,0)),('R2-IQL-A',(1,0)),('R2-IQL-B',(1,0)),('R2-MC-B',(1,0)),('SUP-B',(0,)),('R1-IQL-B-low',(0,)),('R2-IQL-B-low',(0,)),('R2-MC-B-low',(0,))) for m in ms for s in range(3)]
