"""Shift of the averaged right-arm command from the newest plan after a miss, robot runs of the 12-24 model -> out/steps.csv, out/closes.csv"""
import sys; from pathlib import Path
R=Path(__file__).resolve().parents[2]; ME=Path(__file__).resolve().parent; sys.path[:0]=[str(R/'src'),str(R/'analysis/real_1224/ensemble_cause')]
OWN=ME
from common import *   # overrides ME and R
from replay import weights
import re
ON=R/'output/online'; at=pd.read_csv(R/'analysis/real_1224/regrasp/attempts.csv'); at=at[(at.side=='R')&at.src.isin(['1224','old'])]
src={p.stem:p for p in (R/'analysis/real_1224/ensemble_cause/out').glob('eval*.npz')}|{p.stem:p for p in (R/'analysis/jepa_rereach/cache').glob('eval*.npz') if 'newavg' not in p.stem}
ST=[]; CL=[]; fit=[]
for r,f in sorted(src.items()):
    g=at[at.run==r].sort_values('n')
    if not len(g): print('no labels',r); continue
    d=pd.read_csv(ON/r/'inference.csv',usecols=[f'observed_{i}' for i in range(18)]+[f'predicted_{i}' for i in range(9,16)]+['image_monotonic_s']); S=d[[f'observed_{i}' for i in range(18)]].to_numpy(); cmd=d[[f'predicted_{i}' for i in range(9,16)]].to_numpy()
    C=np.load(f)['C'].astype(float); T=len(S); tm=d.image_monotonic_s.to_numpy(); cuts=[0]+[i+1 for i in np.flatnonzero(np.diff(tm)>.5)]+[T]; W=np.zeros((T,50))
    for a,b in zip(cuts[:-1],cuts[1:]): W[a:b],_=weights(C[a:b],S[a:b,16])
    X=pos(C[...,RA]); H=pos(S[:,RA]); A=np.zeros((T,3)); reb=np.zeros((T,7))
    for t in range(T): k=np.flatnonzero(W[t]); reb[t]=W[t,k]@C[t-k,k,RA]
    A=pos(cmd); fit.append((r,np.rad2deg(np.median(np.abs(reb-cmd))),np.rad2deg(np.percentile(np.abs(reb-cmd),99))))
    q=[(int(a),int(b),l) for a,b,l in zip(g.close,g.open,g.label)]; p=float(re.search(r'_([0-9.]+)cm',r).group(1))
    for n,(c,o,l) in enumerate(q):
        s0=0 if n==0 else q[n-1][1]                 # open since
        for t in range(max(s0,c-40),c+1):
            k=np.flatnonzero(W[t]); w=W[t,k]; x=X[t-k,k]; new=X[t,0]; n5=X[t-np.arange(min(5,t+1)),np.arange(min(5,t+1))].mean(0); pre=(t-k)<s0
            e=dict(run=r,pos=p,n=n+1,label=l,prev=q[n-1][2] if n else '',t=t,to=t-c,since=t-s0,wpre=w[pre].sum(),age=w@k,neff=1/(w**2).sum())
            for j,z in enumerate('xyz'): e.update({f'h{z}':H[t,j],f'cmd{z}':A[t,j],f'new{z}':new[j],f'n5{z}':n5[j],f'pre{z}':(w[pre]@(x[pre,j]-new[j])) if pre.any() else 0.,f'post{z}':(w[~pre]@(x[~pre,j]-new[j]))})
            ST.append(e)
        CL.append(dict(run=r,pos=p,n=n+1,label=l,close=c,open=o,since=c-s0))
pd.DataFrame(ST).to_csv(OWN/'out/steps.csv',index=False,float_format='%.5g'); pd.DataFrame(CL).to_csv(OWN/'out/closes.csv',index=False)
F=pd.DataFrame(fit,columns=['run','med','p99']); print(F.describe()); print(F[F.p99>.05].to_string())
