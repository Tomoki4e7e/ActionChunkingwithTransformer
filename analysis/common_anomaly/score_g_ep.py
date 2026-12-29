"""second round, index G (shortfall against what the nearest success demos did H steps later) and control U -> cache/score_g_ep/<name>.npz"""
from pathlib import Path; exec(open(Path(__file__).with_name('score_ep_base.py')).read().split('# ---- D:')[0]); (OWN/'cache/score_g_ep').mkdir(exist_ok=True)
CH={'picture':(0,range(32)),'joints_L':(1,range(0,9)),'joints_R':(1,range(9,18)),'torque_L':(2,range(0,9)),'torque_R':(2,range(9,18)),'touch_R':(3,range(0,11)),'touch_L':(3,range(11,22))}
rel=lambda z:[a-a[:5].mean(0) for a in z]; REL=[torch.cat([rel(z)[m] for z in Ztr]) for m in range(4)]; END=torch.cat([torch.full((len(z[0]),),0,device=DEV)+len(z[0])-1-torch.arange(len(z[0]),device=DEV) for z in Ztr])
@torch.no_grad()
def g(z,own=None,k=20):
    T=len(z[0]); d=sum(d2(lag(z[m],l),BL[i][m],own)/sc[m] for i,l in enumerate(LAG[:3]) for m in range(4)); nn=d.topk(k,1,largest=False).indices; r=rel(z); o={}
    for H in (10,30,50):
        i=nn[torch.clamp(torch.arange(T,device=DEV)-H,min=0)]; i=i+torch.minimum(END[i],torch.full_like(i,H)); G=[];U=[]
        for c,(m,q) in CH.items():
            q=torch.as_tensor(list(q),device=DEV); nb=REL[m][i][:,:,q]; e=nb.mean(1); x=r[m][:,q]; n=e.norm(dim=1); u=e/(n[:,None]+1e-6); s=((nb-e[:,None])*u[:,None]).sum(2).std(1); fl=FL[c]; a=((e-x)*u).sum(1)/(s+fl); b=(x-e).norm(dim=1)/(((nb-e[:,None])**2).sum(2).mean(1).sqrt()+fl); a[:H]=0; b[:H]=0; G.append(a); U.append(b); o[f'G{H}_{c}']=a; o[f'U{H}_{c}']=b
        o[f'G{H}']=torch.stack(G).max(0).values; o[f'U{H}']=torch.stack(U).max(0).values
    return {a:b.float().cpu().numpy() for a,b in o.items()}
FL={c:.1*REL[m][:,list(q)].norm(dim=1).median().item() for c,(m,q) in CH.items()}     # floor of the spread: 10 % of the usual change of the channel
for s in ('test','eval'):
    for n,S in sets[s]: np.savez(OWN/f'cache/score_g_ep/{"emp" if (n in emp) else "demo"}__{n}.npz',S=S[:,[7,16]],**g(nz(F[n])))
for r in pd.read_csv(OWN/'out/holds.csv').run: S=Q(np.load(OWN/f'cache/state_{r}.npy')); np.savez(OWN/f'cache/score_g_ep/real__{r}.npz',S=S[:,[7,16]],**g(nz(feats(r,S))))
