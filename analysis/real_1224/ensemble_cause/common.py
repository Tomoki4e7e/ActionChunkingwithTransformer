"""Loaders and a fast batch FK for the ensemble decomposition. x = up the leg (torso frame, mm), only differences are used."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import sys; from pathlib import Path
ME=Path(__file__).resolve().parent; R=ME.parents[2]; sys.path[:0]=[str(R/'analysis/miss_cause')]
import numpy as np,pandas as pd
from geometry import FK
fk=FK('v5'); RA=slice(9,16); PT=np.array([.181,0,-.04])
def pos(Q,side='R'):
    Q=np.asarray(Q,float); sh=Q.shape[:-1]; Q=Q.reshape(-1,7); M=np.tile(np.eye(4),(len(Q),1,1)); k=0
    for F,a,_ in fk.c[side]:
        M=M@F
        if a is not None:
            u=a/np.linalg.norm(a); K=np.array([[0,-u[2],u[1]],[u[2],0,-u[0]],[-u[1],u[0],0]]); s,c=np.sin(Q[:,k]),np.cos(Q[:,k]); r=np.tile(np.eye(4),(len(Q),1,1)); r[:,:3,:3]=np.eye(3)+s[:,None,None]*K+(1-c)[:,None,None]*(K@K); M=M@r; k+=1
    return (1000*(M[:,:3,:3]@PT+M[:,:3,3])).reshape(*sh,3)
at=pd.read_csv(ME.parent/'regrasp/attempts.csv'); AT=at[(at.side=='R')&(at.src=='1224')]; SEG=pd.read_csv(R/'analysis/regrasp_from_logs/out/segments.csv').set_index('run').close
def runs(at_=None):
    """run -> dict(closes=[(close,open,label)], group 'regrasped'/'failed', first miss t0, end t1 = successful re-close or last empty close)"""
    o={}
    for r,g in AT.groupby('run'):
        g=g.sort_values('n'); q=[(int(a),int(b),l) for a,b,l in zip(g.close,g.open,g.label)]
        if q[0][2]!='empty': continue
        ok=int(SEG[r]) if r in SEG.index else None; q=[c for c in q if ok is None or c[0]<=ok]
        o[r]=dict(closes=q,group='regrasped' if ok else 'failed',t0=q[0][0],t1=q[-1][0])
    return o
rng=np.random.default_rng(0)
def ci(x):
    x=np.asarray(x,float); x=x[np.isfinite(x)]; m=[rng.choice(x,len(x)).mean() for _ in range(4000)]; return f'{x.mean():+.1f} [{np.percentile(m,2.5):+.1f},{np.percentile(m,97.5):+.1f}]'
