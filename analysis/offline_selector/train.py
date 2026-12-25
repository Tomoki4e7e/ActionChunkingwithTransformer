"""Trains every configuration of the README for 5 folds x 3 seeds at once (batched small nets, GPU) -> out/models/<cfg>.pt, out/scores/<cfg>.npz (episode -> (3 seeds, T, 6) scores of the critic that did not see it)
usage: train.py [cfg ...]   cfg = <R1|R2|CTRL>-<IQL|MC>-<A|B|N>[-nodemo] | SUP-<A|B|N> | BEH"""
from data import *
import time, copy, torch, torch.nn as nn, torch.nn.functional as F
GAM=.99; STEPS=int(os.environ.get('STEPS',20000)); BS=512; SEEDS=3; D='cuda'; MD=OUT/'models'; SD=OUT/'scores'; MD.mkdir(exist_ok=True); SD.mkdir(exist_ok=True)
class Lin(nn.Module):
    def __init__(s,M,i,o): super().__init__(); s.w=nn.Parameter(torch.randn(M,i,o)*(1/i)**.5); s.b=nn.Parameter(torch.zeros(M,1,o))
    def forward(s,x): return torch.baddbmm(s.b,x,s.w)
class Net(nn.Module):
    """M independent 2 x 256 nets: (M,B,i) -> (M,B,o)"""
    def __init__(s,M,i,o,h=256,p=.1):
        super().__init__(); s.a,s.b,s.c=Lin(M,i,h),Lin(M,h,h),Lin(M,h,o); s.p=p; s.g=nn.ParameterList([nn.Parameter(torch.ones(M,1,h)) for _ in range(2)])
        with torch.no_grad(): s.c.w*=.1
    def forward(s,x):
        for l,g in ((s.a,s.g[0]),(s.b,s.g[1])): x=F.dropout(F.gelu(F.layer_norm(l(x),(x.shape[-1] if 0 else 256,))*g),s.p,s.training)
        return s.c(x)
def returns(e,mode):
    if mode=='SIZE': r=np.r_[0,np.linalg.norm(e['act'][:-1,:14],axis=1)].astype(np.float32); end,term=e['T'],False
    elif mode=='CTRL': r=np.r_[0,(e['act'][:-1,28:42]*e['dirn'][:-1]).sum(1)].astype(np.float32); end,term=e['T'],False
    else: r,end,term,_,_=e[mode]
    T=e['T']; G=np.zeros(T,np.float32); Rn=np.zeros(T,np.float32); done=np.zeros(T,np.float32); ok=np.zeros(T,bool); last=min(end,T-1); g=0.
    for t in range(last-1,-1,-1): g=r[t+1]+GAM*g; G[t]=g
    for t in range(last):
        h=min(H,last-t); Rn[t]=(r[t+1:t+1+h]*GAM**np.arange(h)).sum(); done[t]=float(term and t+H>=last); ok[t]=term or t+H<=last
    return G,Rn,done,ok
class Data:
    def __init__(s):
        s.eps=load(); s.fo=folds(s.eps); s.n=np.array([e['T'] for e in s.eps]); s.st=np.r_[0,np.cumsum(s.n)]; s.X={}
        for e in s.eps:            # direction of the coming recorded motion, only for the positive control
            S=e['S'][:,ARMS]; d=S[np.minimum(np.arange(e['T'])+20,e['T']-1)]-S; e['dirn']=(d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),np.deg2rad(1.5))).astype(np.float32)
        f=OUT/'feat.pt'; s.feat=torch.load(f,weights_only=False) if f.is_file() else None
        if s.feat is None: s.feat=[Feat([e for e,q in zip(s.eps,s.fo) if q!=-2 and q!=k]) for k in range(5)]; torch.save(s.feat,f)
        a=np.concatenate([e['act'] for e in s.eps]); s.am,s.asd=a[:,:42].mean(0),a[:,:42].std(0); s.A=s.na(a); s.K=s.na(np.nan_to_num(np.concatenate([e['cand'] for e in s.eps])))
        s.Al=torch.as_tensor(low(a),device=D); s.Kl=torch.as_tensor(low(np.nan_to_num(np.concatenate([e['cand'] for e in s.eps]))),device=D)
        s.ok=torch.as_tensor(np.concatenate([e['cok'] for e in s.eps]),device=D); s.ep=np.repeat(np.arange(len(s.eps)),s.n)
        # classifier target: candidate nearest to the executed segment (arm in units of the logged spread + gripper targets)
        d=((s.K-s.A[:,None])**2).mean(-1).masked_fill(~s.ok,1e9); s.near=d.argmin(1)
    def na(s,a): return torch.as_tensor(np.concatenate([np.clip((a[...,:42]-s.am)/s.asd,-8,8),a[...,42:]*2-1],-1).astype(np.float32),device=D)
    def x(s,v):
        if v not in s.X: s.X={v:torch.stack([torch.as_tensor(np.concatenate([f(e['S'],e['F'],e['F0'],v) for e in s.eps]),device=D) for f in s.feat])}
        return s.X[v]
    def train_eps(s,k,nodemo=False): return np.array([(q>=0 and q!=k) or (q==-1 and not nodemo) for q in s.fo])
    def judge(s): return np.where(s.fo>=0,s.fo,0)             # the fold whose critic did not see the episode (staged, demos: 0)
def sampler(pools):
    n=max(len(p) for p in pools); P=torch.stack([torch.as_tensor(np.resize(np.random.default_rng(i).permutation(p),n)) for i,p in enumerate(pools)]).to(D); L=torch.tensor([len(p) for p in pools],device=D)
    M=len(pools); return lambda B:P.gather(1,(torch.rand(M,B,device=D)*L[:,None]).long())
def behaviour(dt):
    """per fold: Gaussian of the arm part, closed probability of the gripper targets, given state A; support limits from 10 % of the training runs that are left out"""
    X=dt.x('A'); r=np.random.default_rng(0); tr,ca=[],[]
    for k in range(5): m=dt.train_eps(k); i=np.flatnonzero(m); c=r.permutation(i)[:len(i)//10]; ca.append(np.flatnonzero(np.isin(dt.ep,c))); tr.append(np.flatnonzero(np.isin(dt.ep,np.setdiff1d(i,c))))
    torch.manual_seed(0); net=Net(5,X.shape[-1],42*2+6).to(D); o=torch.optim.AdamW(net.parameters(),3e-4,weight_decay=1e-3); S=sampler(tr); m=torch.arange(5,device=D)[:,None]
    def nll(i,a):
        y=net(X[m,i]); mu,ls=y[...,:42],y[...,42:84].clamp(-4,2); return ((a[...,:42]-mu)**2*torch.exp(-2*ls)/2+ls).mean(-1)+F.binary_cross_entropy_with_logits(y[...,84:],(a[...,42:]+1)/2,reduction='none').mean(-1)
    for t in range(STEPS//2): i=S(BS); l=nll(i,dt.A[i]).mean(1).sum(); o.zero_grad(); l.backward(); o.step()
    net.eval(); N=len(dt.A); dist=torch.zeros(5,N,6); pg=torch.zeros(5,N,6); own=torch.zeros(5,N); opg=torch.zeros(5,N)
    with torch.no_grad():
        for a in range(0,N,4096):
            i=torch.arange(a,min(a+4096,N),device=D)[None].expand(5,-1); y=net(X[m,i]); mu,ls=y[...,:42],y[...,42:84].clamp(-4,2); lp=lambda q:torch.where(q>0,F.logsigmoid(y[...,84:] if q.dim()==3 else y[...,84:][...,None,:]),F.logsigmoid(-(y[...,84:] if q.dim()==3 else y[...,84:][...,None,:]))).amin(-1).exp()
            K=dt.K[i]; A=dt.A[i]; dist[:,a:a+4096]=((K[...,:42]-mu[...,None,:])**2*torch.exp(-2*ls)[...,None,:]).mean(-1).cpu(); own[:,a:a+4096]=((A[...,:42]-mu)**2*torch.exp(-2*ls)).mean(-1).cpu(); pg[:,a:a+4096]=lp(K[...,42:]).cpu(); opg[:,a:a+4096]=lp(A[...,42:]).cpu()
    lim=torch.stack([own[k,ca[k]].quantile(.99) for k in range(5)]); print('support limit (mean squared z) per fold',lim.numpy().round(2),'| median of left-out logged segments',[round(float(own[k,ca[k]].median()),2) for k in range(5)],'| logged segments with a gripper target of p < .01:',[round(float((opg[k,ca[k]]<.01).float().mean()),3) for k in range(5)])
    j=torch.as_tensor(dt.judge()[dt.ep]); ix=torch.arange(N); np.savez(SD/'BEH.npz',dist=(dist[j,ix]/lim[j][:,None]).numpy(),pg=pg[j,ix].numpy(),own=(own[j,ix]/lim[j]).numpy()); torch.save(dict(net=net.state_dict(),lim=lim),MD/'BEH.pt')
def run(dt,cfg):
    t0=time.time(); q=cfg.split('-'); A_,K_=(dt.Al,dt.Kl) if 'low' in q else (dt.A,dt.K); nod='nodemo' in q; sup=q[0]=='SUP'; v=q[1] if sup else q[2]; X=dt.x(v); M=5*SEEDS; fk=np.repeat(np.arange(5),SEEDS); m=torch.as_tensor(fk,device=D)[:,None]; torch.manual_seed(0); nx=X.shape[-1]
    if not sup: G,Rn,done,ok=[np.concatenate(z) for z in zip(*[returns(e,q[0]) for e in dt.eps])]
    else: ok=np.concatenate([np.arange(e['T'])<e['T']-H if e['dressed'] else np.zeros(e['T'],bool) for e in dt.eps])
    S=sampler([np.flatnonzero(ok&np.isin(dt.ep,np.flatnonzero(dt.train_eps(k,nod)))) for k in fk]); Q=nn.ModuleList([Net(M,nx+A_.shape[1],1,p=.1 if sup else 0.) for _ in range(1 if sup else 2)]).to(D); par=list(Q.parameters())
    iql=not sup and q[1]=='IQL'
    if iql: V=Net(M,nx,1,p=0.).to(D); QT=copy.deepcopy(Q).eval(); par+=list(V.parameters())
    if not sup: G,Rn,done=[torch.as_tensor(z,device=D) for z in (G,Rn,done)]
    if iql: g_=np.concatenate([returns(e,q[0])[0] for e,z in zip(dt.eps,dt.fo) if z!=-2]); lo,hi=float(g_.min()),float(g_.max())
    o=torch.optim.AdamW(par,3e-4,weight_decay=1e-3); N=len(A_); log=[]
    for t in range(STEPS):
        if t%2000==0: guard()
        i=S(BS if not sup else 256); x=X[m,i]
        if sup:
            K=K_[i]; B=K.shape[1]; s=Q[0](torch.cat([x[:,:,None].expand(-1,-1,6,-1),K],-1).reshape(M,B*6,-1)).view(M,B,6).masked_fill(~dt.ok[i],-1e9); l=F.cross_entropy(s.reshape(-1,6),dt.near[i].reshape(-1)); L=l*M
        else:
            xa=torch.cat([x,A_[i]],-1); p=[n(xa)[...,0] for n in Q]
            if iql:
                with torch.no_grad(): qt=torch.minimum(*[n(xa)[...,0] for n in QT]); V.eval(); y=Rn[i]+GAM**H*(1-done[i])*V(X[m,(i+H).clamp_max(N-1)])[...,0]; V.train(); y=y.clamp(lo,hi)
                u=qt-V(x)[...,0]; lv=(torch.where(u>0,.8,.2)*u**2).mean()
            else: y=G[i]; lv=0.
            l=sum(((a-y)**2).mean() for a in p); L=(l+lv)*M
        o.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(par,50.); o.step()
        if iql:
            with torch.no_grad():
                for a,b in zip(QT.parameters(),Q.parameters()): a.lerp_(b,.005)
        if t%5000==4999: log.append(round(float(l),4))
    Q.eval(); out=torch.zeros(SEEDS,N,6); act=torch.zeros(SEEDS,N); val=torch.zeros(SEEDS,N); j=torch.as_tensor(dt.judge()[dt.ep],device=D)
    if iql: V.eval()
    with torch.no_grad():
        for k in range(5):
            idx=torch.nonzero(j==k)[:,0]
            for b in idx.split(2048):
                x=X[k][b]; K=K_[b]; sel=slice(k*SEEDS,(k+1)*SEEDS)
                full=lambda z:torch.cat([z.new_zeros(k*SEEDS,*z.shape),z[None].expand(SEEDS,*z.shape),z.new_zeros(M-(k+1)*SEEDS,*z.shape)])
                z=full(torch.cat([x[:,None].expand(-1,6,-1),K],-1).reshape(len(b)*6,-1)); out[:,b.cpu()]=torch.stack([n(z)[sel,:,0] for n in Q]).amin(0).view(SEEDS,len(b),6).cpu()
                z=full(torch.cat([x,A_[b]],-1)); act[:,b.cpu()]=torch.stack([n(z)[sel,:,0] for n in Q]).amin(0).cpu()
                if iql: val[:,b.cpu()]=V(full(x))[sel,:,0].cpu()
    np.savez(SD/f'{cfg}.npz',q=out.numpy(),logged=act.numpy(),v=val.numpy()); torch.save(dict(Q=Q.state_dict(),nx=nx,v=v,n=len(Q),low='low' in q),MD/f'{cfg}.pt'); print(cfg,'loss',log,round(time.time()-t0),'s',flush=True)
ALL=['CTRL-IQL-A']+[f'{r}-{a}-{v}' for r in ('R1','R2') for a in ('IQL','MC') for v in 'ABN']+['SUP-A','SUP-B','SUP-N','R1-IQL-B-nodemo','R1-IQL-A-nodemo']
if __name__=='__main__':
    guard(); dt=Data(); np.savez(OUT/'norm.npz',am=dt.am,asd=dt.asd); np.savez(SD/'index.npz',names=[e['name'] for e in dt.eps],n=dt.n,fold=dt.fo,judge=dt.judge()); print('steps',len(dt.A),flush=True)
    for c in sys.argv[1:] or ['BEH']+ALL:
        behaviour(dt) if c=='BEH' else run(dt,c)
    print('done')
