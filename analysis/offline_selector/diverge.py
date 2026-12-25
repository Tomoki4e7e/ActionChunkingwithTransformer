"""Why does IQL exceed the possible returns? short runs, only TRAINING-data value ranges are looked at (no selector number)."""
import train as Tn; from train import *
dt=Data(); X=dt.x('A'); z=[returns(e,'R1') for e in dt.eps]; G,Rn,done,ok=[np.concatenate(q) for q in zip(*z)]; fk=np.arange(5); m=torch.arange(5,device=D)[:,None]; idx=[np.flatnonzero(ok&np.isin(dt.ep,np.flatnonzero(dt.train_eps(k)))) for k in fk]; Gt,Rt,dn=[torch.as_tensor(q,device=D) for q in (G,Rn,done)]; print('training return range',G[idx[0]].min(),G[idx[0]].max(),'done share',done[idx[0]].mean())
endpos=torch.as_tensor(np.concatenate([np.full(e['T'],min(e['R1'][1],e['T']-1))-np.arange(e['T']) for e in dt.eps]),device=D); dr=torch.as_tensor(np.concatenate([np.full(e['T'],int(e['dressed'])+2*(not e['real'])) for e in dt.eps]),device=D)
for name,tau,drop,clip,tv in (('as run',.8,.1,0,0),('no expectile',.5,.1,0,0),('no dropout',.8,0.,0,0),('slow V target',.8,.1,0,1),('clipped target',.8,.1,1,0)):
    torch.manual_seed(0); S=sampler(idx); Q=nn.ModuleList([Net(5,X.shape[-1]+48,1,p=drop) for _ in range(2)]).to(D); V=Net(5,X.shape[-1],1,p=drop).to(D); QT=copy.deepcopy(Q).eval(); VT=copy.deepcopy(V).eval(); o=torch.optim.AdamW([*Q.parameters(),*V.parameters()],3e-4,weight_decay=1e-3); N=len(dt.A); lg=[]
    lo,hi=float(G[idx[0]].min()),float(G[idx[0]].max())
    for t in range(12000):
        i=S(512); x=X[m,i]; xa=torch.cat([x,dt.A[i]],-1)
        with torch.no_grad():
            qt=torch.minimum(*[n(xa)[...,0] for n in QT]); j=(i+H).clamp_max(N-1)
            if tv: vn=VT(X[m,j])[...,0]
            else: V.eval(); vn=V(X[m,j])[...,0]; V.train()
            y=Rt[i]+GAM**H*(1-dn[i])*vn; y=y.clamp(lo,hi) if clip else y
        u=qt-V(x)[...,0]; l=sum(((n(xa)[...,0]-y)**2).mean() for n in Q)+(torch.where(u>0,tau,1-tau)*u**2).mean(); o.zero_grad(); (l*5).backward(); o.step()
        with torch.no_grad():
            for a,b in zip([*QT.parameters(),*VT.parameters()],[*Q.parameters(),*V.parameters()]): a.lerp_(b,.005)
        if t%3000==2999: lg.append((round(float(y.max()),1),round(float(y.mean()),2)))
    V.eval(); i=S(4096); v=V(X[m,i])[...,0].detach(); e=endpos[i]; w=dr[i]; print(f'{name:16s} target max/mean every 3000',lg,'| V 1/50/99 %',torch.quantile(v,torch.tensor([.01,.5,.99],device=D)).cpu().numpy().round(2),'| mean V by steps to the end 0-10/10-50/50-150/150+:',{n:[round(float(v[(w==c)&(e>=a)&(e<b)].mean()),2) for a,b in ((0,10),(10,50),(50,150),(150,9999))] for n,c in (('not dressed',0),('dressed',1),('demo',3))},'| same for the return',{n:[round(float(Gt[i][(w==c)&(e>=a)&(e<b)].mean()),2) for a,b in ((0,10),(10,50),(50,150),(150,9999))] for n,c in (('not dressed',0),('dressed',1),('demo',3))} if name=='as run' else '',flush=True)
