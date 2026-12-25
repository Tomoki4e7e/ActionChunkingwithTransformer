"""Newest plan on unseen demos (all 40, every 2nd frame, out/plans): displacement chunk[k]-observed along the ACTUAL demo motion of the next 20 steps, frames where the demo moves >= 2 deg rms per arm."""
from common import *
deg=np.rad2deg; r={}
for f in sorted((OUT/'plans').glob('demo_*.npz')):
    z=np.load(f); S,t=z['S'].astype(float),z['t']; ok=t+20<len(S); t=t[ok]
    first={s:(np.flatnonzero(S[:,W[s]]<.025)[:1].tolist()+[len(S)])[0] for s in 'LR'}; both=max(first.values())
    for s in 'LR':
        a=ARM[s]; d=S[t+20][:,a]-S[t][:,a]; go=deg(np.sqrt((d**2).mean(1)))>=2; u=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-9)
        ph=np.where(t<first[s]-20,'1 approach',np.where(t<first[s],'2 last 20 before close',np.where(t<both,'3 other','4 pull after both')))
        for p in np.unique(ph):
            m=go&(ph==p)
            if not m.any(): continue
            for n,v in [('demo+1',S[t+1][:,a]-S[t][:,a]),('demo+5',S[t+5][:,a]-S[t][:,a]),('demo+20',d)]+[(f'{q}[{k}]',z[q][ok][:,k,a]-S[t][:,a]) for q in ('p4','p13') for k in (0,4,19)]: r.setdefault((p,n),[]).append(deg((v*u).sum(1))[m])
print(pd.Series({k:round(float(np.median(np.concatenate(v))),2) for k,v in r.items()}).unstack()[['demo+1','demo+5','demo+20']+[f'{q}[{k}]' for q in ('p4','p13') for k in (0,4,19)]].to_string(),'\n',{k[0]:sum(map(len,v)) for k,v in r.items() if k[1]=='demo+1'})
