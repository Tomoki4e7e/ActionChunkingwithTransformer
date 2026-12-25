"""Is the critic sane? value ranges against the returns that exist in the data; positive control"""
from data import *
import train as Tn
eps=load(); ix=np.load(OUT/'scores/index.npz'); fo=ix['fold']; ep=np.repeat(np.arange(len(eps)),ix['n']); nat=np.isin(ep,np.flatnonzero(fo>=0))
for r in ('R1','R2'):
    G=np.concatenate([Tn.returns(e,r)[0] for e in eps])[nat]; print(r,'observed discounted return, held-out natural runs: 1/50/99 %',np.percentile(G,[1,50,99]).round(2))
    for g in sorted((OUT/'scores').glob(f'{r}-*.npz')): z=np.load(g); q,l,v=z['q'][:,nat],z['logged'][:,nat],z['v'][:,nat]; print(f'  {g.stem:18s} logged Q 1/50/99 % per seed',[np.percentile(a,[1,50,99]).round(2).tolist() for a in l],'corr with return',[round(np.corrcoef(a,G)[0,1],2) for a in l],'candidates 99 %',np.percentile(q,99).round(2),'max',q.max().round(1))
