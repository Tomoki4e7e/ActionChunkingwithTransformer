"""third round, index P -> cache/score_p_ep/<name>.npz"""
from pathlib import Path; exec(open(Path(__file__).with_name('score_ep_base.py')).read().split('# ---- D:')[0]); (OWN/'cache/score_p_ep').mkdir(exist_ok=True)
CH={'picture':(0,range(32)),'joints_L':(1,range(0,9)),'joints_R':(1,range(9,18)),'torque_L':(2,range(0,9)),'torque_R':(2,range(9,18)),'touch_R':(3,range(0,11)),'touch_L':(3,range(11,22))}
DIM=[b.shape[1] for b in B0]; sp=np.cumsum([0]+DIM); NO=sum(DIM); rel=lambda z:torch.cat([(a-a[:5].mean(0))*np.sqrt(DIM[m]) for m,a in enumerate(z)],1); ab=lambda z:torch.cat([a*np.sqrt(DIM[m]) for m,a in enumerate(z)],1)
XA,XR=[ab(z) for z in Ztr],[rel(z) for z in Ztr]; hist=lambda x:torch.cat([lag(x,l) for l in (30,40,60)],1)
class Net(torch.nn.Module):
    def __init__(s,kind): super().__init__(); N=torch.nn; s.kind=kind; i=NO+4 if kind=='X' else 3*NO; s.f=N.Sequential(N.Linear(i,256),N.ReLU(),N.Dropout(.2),N.Linear(256,256),N.ReLU(),N.Dropout(.2),N.Linear(256,2*NO))
    def forward(s,x,hide=None):
        if s.kind=='X': k=torch.ones(len(x),NO,device=DEV); [k[:,sp[m]:sp[m+1]].mul_(1-hide[:,m:m+1]) for m in range(4)]; x=torch.cat([x*k,hide],1)
        m,v=s.f(x).chunk(2,1); return m,v.clamp(-4,3)
def fit(kind,seed):
    torch.manual_seed(seed); n=Net(kind).to(DEV); o=torch.optim.AdamW(n.parameters(),1e-3,weight_decay=1e-2); X=torch.cat([x if kind=='X' else hist(x) for x in XA]); Y=torch.cat(XR); g=torch.randperm(len(tr),device=DEV); va=torch.isin(ID,g[:15]); ti,vi=torch.where(~va)[0],torch.where(va)[0]; best=(1e9,None)
    def L(i,gen=None):
        if kind=='T': m,s=n(X[i]); return (.5*((Y[i]-m)/s.exp())**2+s).mean()
        q=torch.arange(len(i),device=DEV)%4; h=torch.nn.functional.one_hot(q,4).float(); 
        if n.training: h=torch.maximum(h,(torch.rand(len(i),4,device=DEV)<.25).float()); al=h.all(1); h[al]=torch.nn.functional.one_hot(q[al],4).float()
        m,s=n(X[i]+(.05*torch.randn_like(X[i]) if n.training else 0),h); l=.5*((Y[i]-m)/s.exp())**2+s; w=torch.zeros_like(l); [w[:,sp[k]:sp[k+1]].add_(h[:,k:k+1]/DIM[k]) for k in range(4)]; return (l*w).sum()/w.sum()
    for k in range(4000):
        n.train(); l=L(ti[torch.randint(len(ti),(1024,),device=DEV)]); o.zero_grad(); l.backward(); o.step()
        if k%200==199:
            n.eval()
            with torch.no_grad(): v=L(vi).item()
            if v<best[0]: best=(v,{a:b.clone() for a,b in n.state_dict().items()})
    n.load_state_dict(best[1]); print(kind,seed,round(best[0],3),flush=True); return n.eval()
nets={k:[fit(k,s) for s in range(3)] for k in 'XT'}
FL={c:.1*torch.cat(XR)[:,sp[m]:sp[m+1]][:,list(q)].norm(dim=1).median().item() for c,(m,q) in CH.items()}
avg=lambda v,k=10:torch.cumsum(torch.cat([v[:1].repeat(k),v]),0)[k:]/k-torch.cumsum(torch.cat([v[:1].repeat(k),v]),0)[:-k]/k
@torch.no_grad()
def p(z):
    x,r=ab(z),rel(z); o={}
    for kind in 'XT':
        for c,(m,q) in CH.items():
            i=sp[m]+torch.as_tensor(list(q),device=DEV); h=torch.zeros(len(x),4,device=DEV); h[:,m]=1; y=[n(x,h) if kind=='X' else n(hist(x)) for n in nets[kind]]; e=torch.stack([a[:,i] for a,_ in y]).mean(0); v=torch.stack([a[:,i]**2+(2*b[:,i]).exp() for a,b in y]).mean(0)-e**2
            n=e.norm(dim=1); u=e/(n[:,None]+1e-6); a=((e-r[:,i])*u).sum(1)/((u**2*v).sum(1).sqrt()+FL[c]); b=((e-r[:,i])**2).sum(1).sqrt()/(v.sum(1).sqrt()+FL[c])
            if kind=='T': a[:30]=0; b[:30]=0
            o[f'{kind}_{c}']=avg(a); o[f'U{kind}_{c}']=avg(b)
    return {a:b.float().cpu().numpy() for a,b in o.items()}
O={}
for s in ('test','eval'):
    for n,S in sets[s]: O[('emp__' if (n in emp) else 'demo__')+n]=(S,p(nz(F[n])))
for r in pd.read_csv(OWN/'out/holds.csv').run: S=Q(np.load(OWN/f'cache/state_{r}.npy')); O['real__'+r]=(S,p(nz(feats(r,S))))
K=list(next(iter(O.values()))[1]); q99={k:np.quantile(np.concatenate([v[1][k] for n,v in O.items() if n.startswith('demo')]),.99) for k in K}; print({k:round(float(v),2) for k,v in q99.items()})
for n,(S,o) in O.items():
    o={k:v/q99[k] for k,v in o.items()}; mx=lambda pre:np.max([o[f'{a}_{c}'] for a in pre for c in CH],0); np.savez(OWN/f'cache/score_p_ep/{n}.npz',S=S[:,[7,16]],P=mx('XT'),PX=mx('X'),PT=mx('T'),PU=mx(['UX','UT']),**o)
