"""④'s plans for every step, CPU, 2 threads -> cache/<src>__<name>.npz (t, p: T x 50 x 18 float32). Resumable.
sets: demos = 40 unseen demos (all steps); real = natural / staged first closes given by scenes.csv windows"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import sys,time; from pathlib import Path
import numpy as np,torch; torch.set_num_threads(2)
R=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(R/'src')); C=Path(__file__).resolve().parent/'cache'; C.mkdir(exist_ok=True)
from regrasp_reach_eval import Planner,demo_episodes,real_episodes
CK=R/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt'; pl=Planner(CK,'cpu')
def go(e,t):
    f=C/f"{e['src']}__{e['name']}.npz"
    if f.is_file(): return
    t0=time.time(); o=np.concatenate([pl(list(e['S'][t[a:a+8]]),[e['img'](int(i)) for i in t[a:a+8]])[...,:18] for a in range(0,len(t),8)]).astype(np.float32); np.savez(f,t=t,p=o,S=e['S']); print(e['src'],e['name'],len(t),round(time.time()-t0),flush=True)
if sys.argv[1]=='demos':
    for s in ('test','eval'):
        for e in demo_episodes(R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb',s): go(e,np.arange(len(e['S'])))
else:
    for r in sys.argv[2:]: e=next(real_episodes(str(R/f'output/online/{r}'),1)); go(e,np.arange(len(e['S'])))
