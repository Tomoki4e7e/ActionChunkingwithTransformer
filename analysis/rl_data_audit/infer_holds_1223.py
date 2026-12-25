"""④'s plans close-50 .. open+10 of every close (both hands) of binary-gripper runs after the joint_6 fix for the ⑬ runs of 12-23 (dense_m4 only reaches about 110 steps after the first closes) -> cache_holds/<run>.npz (t, p). CPU, 2 threads, resumable."""
import sys; sys.argv=['infer.py','real']
from infer import *
import pandas as pd
D=C.parent/'cache_holds'; D.mkdir(exist_ok=True); OUT=C.parent/'out'
l=pd.read_csv(OUT/'labels.csv'); c=pd.read_csv(OUT/'closes_all.csv'); l=l[l.j6&(l.binary==True)&l.run.str.contains('eval_m13')]
l['o']=np.where(l.staged,0,np.where(l.run.str.contains('off16k'),1,np.where(l.run.str.contains('base_policy'),3,2))); n0=0
for r in l.sort_values(['o','run']).run:
    f=D/f'{r}.npz'
    if f.is_file(): continue
    e=next(real_episodes(str(R/f'output/online/{r}'),1)); T=len(e['S']); need=np.zeros(T,bool); t0=time.time()
    for k in c[c.run==r].itertuples(): need[max(0,k.close-50):(k.open+10 if k.open>0 else T)]=True
    t=np.flatnonzero(need)
    if not len(t): print('no close',r); continue
    p=np.concatenate([pl(list(e['S'][t[a:a+8]]),[e['img'](int(i)) for i in t[a:a+8]])[...,:18] for a in range(0,len(t),8)]).astype(np.float32); np.savez(D/f'.{r}.tmp.npz',t=t,p=p); (D/f'.{r}.tmp.npz').rename(f); n0+=len(t); print(r,len(t),round(time.time()-t0),n0,flush=True)
print('done')
