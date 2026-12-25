"""Newest-plan-only command (c[0] of every query) of ④ on recorded real frames: per-step change, max over 14 arm joints. Consecutive frames, both models from replay/."""
from common import *
A=[*range(7)]+[*range(9,16)]
for m in ('m4','m13'):
    raw=[];pl=[];l=[]
    for f in sorted((REAL/'replay').glob(f'*_{m}.npy')):
        P=np.load(f).astype(float);T=len(P)
        r=P[:,0][:,A]; e=[]
        for t in range(T):
            q=np.arange(max(0,t-49),t+1);w=np.exp(-.01*np.arange(len(q)));e.append(w@np.array([P[i][t-i][A] for i in q])/w.sum())
        raw.append(np.rad2deg(np.abs(np.diff(r,axis=0)).max(1)));pl.append(np.rad2deg(np.abs(np.diff(e,axis=0)).max(1)))
    for n,x in (('newest',raw),('k=.01',pl)): x=np.concatenate(x);print(m,n,'n',len(x),'median/95/99/max deg per step',np.percentile(x,[50,95,99,100]).round(2))
S=np.load(DATA/'train/robot_states.npy',mmap_mode='r');n=np.diff(np.load(DATA/'train/episode_end.npy'),prepend=0)
x=np.concatenate([np.rad2deg(np.abs(np.diff(np.asarray(S[i,:n[i]],float)[:,A],axis=0)).max(1)) for i in range(len(n))]);print('demos',np.percentile(x,[50,95,99,100]).round(2))
