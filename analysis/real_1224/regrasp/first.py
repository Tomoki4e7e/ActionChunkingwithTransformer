"""First right closes: which quantity separates miss from hold WITHIN a sock position? AUC over pairs of the same position (run bootstrap), 1224 and earlier runs separately. AUC > .5: larger in misses."""
import numpy as np,pandas as pd; rng=np.random.default_rng(0)
d=pd.read_csv('attempts.csv'); d['drel']=d.hy-d.oyr; d['drelx']=d.hx-d.oxr; d['side_in']=d.py_
d['k']=np.where(d.label.isin(['empty','none']),1,np.where((d.label=='grasp')&(d.held>=60),0,-1))
def auc(q,f):
    a=n=0
    for p,g in q.groupby('pos'):
        x,y=g[g.k==1][f].dropna().to_numpy(),g[g.k==0][f].dropna().to_numpy()
        if len(x) and len(y): z=x[:,None]-y; a+=(z>0).sum()+.5*(z==0).sum(); n+=z.size
    return a/n if n else np.nan
def ci(q,f,B=600):
    o=[]; G=[g for _,g in q.groupby('pos')]
    for _ in range(B): o.append(auc(pd.concat([g.iloc[rng.integers(0,len(g),len(g))] for g in G]),f))
    return np.nanpercentile(o,[2.5,97.5])
FE=['px_','py_','pz_','ax','ay','az','hx','hy','drel','drelx','oyr','oxr','owidth','otilt','tq','speed','close','pre']+[f'j{i}' for i in range(1,8)]
for s in 'RL':
    a=d[(d.side==s)&(d.n==1)&(d.k>=0)]; 
    if s=='L': a=a.assign(drel=a.hy-a.oyl,drelx=a.hx-a.oxl)
    N,O=a[a.src=='1224'],a[a.src=='old']; print(s,'1224 miss/hold',(N.k==1).sum(),(N.k==0).sum(),'old',(O.k==1).sum(),(O.k==0).sum(),'features',len(FE))
    for f in FE: x,y=ci(N,f),ci(O,f); print(f'{f:7s} 1224 {auc(N,f):.2f} [{x[0]:.2f},{x[1]:.2f}]  old {auc(O,f):.2f} [{y[0]:.2f},{y[1]:.2f}]')
a=d[(d.side=='R')&(d.n==1)&(d.k>=0)]; g=a.assign(src=a.src.str[:4]).groupby(['pos','src','k'])[['drel','drelx','px_','py_','pz_','oyr']]; print(g.median().round(1).assign(n=g.size()).to_string())
