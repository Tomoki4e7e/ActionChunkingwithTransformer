"""v2 critics (README, section v2, B): train_v2.py <cfg ...>; cfg = <R1|R2>-<IQL|MC>-B-c<lam>[arm] | SUP5-B. Settings as train.py -> out_v2/models, out_v2/scores"""
from v2 import *
import train as Tn; from train import *
def creturns(e,mode,lam,arm):
    """as train.returns, minus the discounted coherence costs from the NEXT step on"""
    r,end,term,_,_=e[mode]; c=lam*logged(e)[1][:,int(arm)]; T=e['T']; G=np.zeros(T,np.float32); Rn=np.zeros(T,np.float32); done=np.zeros(T,np.float32); ok=np.zeros(T,bool); last=min(end,T-1); g=0.
    for t in range(last-1,-1,-1): g=r[t+1]+GAM*(g-(c[t+1] if t+1<last else 0.)); G[t]=g
    for t in range(last):
        h=min(H,last-t); Rn[t]=(r[t+1:t+1+h]*GAM**np.arange(h)).sum()-(c[t+1:t+h]*GAM**np.arange(1,h)).sum(); done[t]=float(term and t+H>=last); ok[t]=term or t+H<=last
    return G,Rn,done,ok,c.astype(np.float32)
def run2(dt,cfg):
    t0=time.time(); q=cfg.split('-'); lam,arm=parse(cfg); iql=q[1]=='IQL'; X=dt.x('B'); M=5*SEEDS; fk=np.repeat(np.arange(5),SEEDS); m=torch.as_tensor(fk,device=D)[:,None]; torch.manual_seed(0); nx=X.shape[-1]
    G,Rn,done,ok,c=[np.concatenate(z) for z in zip(*[creturns(e,q[0],lam,arm) for e in dt.eps])]; g_=G[np.isin(dt.ep,np.flatnonzero(dt.fo!=-2))]; lo,hi=float(g_.min()),float(g_.max())
    U=torch.as_tensor(np.concatenate([ufeat(logged(e)[0],e['S']) for e in dt.eps]),device=D); S=sampler([np.flatnonzero(ok&np.isin(dt.ep,np.flatnonzero(dt.train_eps(k)))) for k in fk])
    Q=nn.ModuleList([Net(M,nx+dt.A.shape[1],1,p=0.) for _ in range(2)]).to(D); par=list(Q.parameters()); G,Rn,done,c=[torch.as_tensor(z,device=D) for z in (G,Rn,done,c)]
    if iql: V=Net(M,nx+18,1,p=0.).to(D); QT=copy.deepcopy(Q); par+=list(V.parameters()); v=lambda i:V(torch.cat([X[m,i],U[i]],-1))[...,0]
    o=torch.optim.AdamW(par,3e-4,weight_decay=1e-3); N=len(dt.A); log=[]
    for t in range(STEPS):
        if t%2000==0: guard()
        i=S(BS); xa=torch.cat([X[m,i],dt.A[i]],-1); p=[n(xa)[...,0] for n in Q]; lv=0.; y=G[i]
        if iql:
            with torch.no_grad(): qt=torch.minimum(*[n(xa)[...,0] for n in QT])-c[i]; y=(Rn[i]+GAM**H*(1-done[i])*v((i+H).clamp_max(N-1))).clamp(lo,hi)
            u=qt-v(i); lv=(torch.where(u>0,.8,.2)*u**2).mean()
        l=sum(((a-y)**2).mean() for a in p); o.zero_grad(); ((l+lv)*M).backward(); nn.utils.clip_grad_norm_(par,50.); o.step()
        if iql:
            with torch.no_grad():
                for a,b in zip(QT.parameters(),Q.parameters()): a.lerp_(b,.005)
        if t%5000==4999: log.append(round(float(l),4))
    out=torch.zeros(SEEDS,N,6); act=torch.zeros(SEEDS,N); j=torch.as_tensor(dt.judge()[dt.ep],device=D)
    with torch.no_grad():
        for k in range(5):
            sel=slice(k*SEEDS,(k+1)*SEEDS)
            for b in torch.nonzero(j==k)[:,0].split(2048):
                z=torch.cat([X[k][b][:,None].expand(-1,7,-1),torch.cat([dt.K[b],dt.A[b][:,None]],1)],-1).reshape(1,len(b)*7,-1).expand(M,-1,-1); y=torch.stack([n(z)[sel,:,0] for n in Q]).amin(0).view(SEEDS,len(b),7).cpu(); out[:,b.cpu()]=y[...,:6]; act[:,b.cpu()]=y[...,6]
    np.savez(OUT2/f'scores/{cfg}.npz',q=out.numpy(),logged=act.numpy()); torch.save(dict(Q=Q.state_dict(),nx=nx,v='B',n=2,low=False),OUT2/f'models/{cfg}.pt')
    nat=np.isin(dt.ep,np.flatnonzero(dt.fo>=0)); print(cfg,'loss',log,'return range',round(lo,2),round(hi,2),'held-out logged Q 1/50/99 %',np.percentile(act.numpy()[:,nat],[1,50,99]).round(2),'corr with return',[round(np.corrcoef(a[nat],G.cpu().numpy()[nat])[0,1],2) for a in act.numpy()],round(time.time()-t0),'s',flush=True)
if __name__=='__main__':
    guard(); dt=Data(); assert np.allclose(dt.am,np.load(OUT/'norm.npz')['am'])
    for c in sys.argv[1:]:
        if c=='SUP5-B':
            Tn.MD,Tn.SD=OUT2/'models',OUT2/'scores'; dt.ok[:,0]=False; dt.near=((dt.K-dt.A[:,None])**2).mean(-1).masked_fill(~dt.ok,1e9).argmin(1); Tn.run(dt,'SUP-B'); [(OUT2/d/f'SUP-B.{x}').rename(OUT2/d/f'SUP5-B.{x}') for d,x in (('models','pt'),('scores','npz'))]
        else: run2(dt,c)
