"""plans of the 12-24 model at ages 30 and 49, all 216 values, normalised -> cache/p216/<name>.npz (P: T,2,216 made at t; x: measured, same units)    usage: plans216.py demo|real i n"""
import os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
from pathlib import Path; R=Path(__file__).resolve().parents[2]; OWN=Path(__file__).resolve().parent; os.chdir(R); sys.path.insert(0,str(R/'src')); (OWN/'cache/p216').mkdir(parents=True,exist_ok=True)
import numpy as np,pandas as pd,torch,cv2; torch.set_num_threads(2); cv2.setNumThreads(1)
from concurrent.futures import ThreadPoolExecutor; from regrasp_reach_eval import Planner,demo_episodes; from residual_tactile import load_demos
DS='dataset/prepro_data/sock_regrasping_dataset_v4_rgb'; pl=Planner(R/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt','cuda:0'); st=pl.stats; kind,i,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); ex=ThreadPoolExecutor(3)
def go(nm,S,img):
    f=OWN/f'cache/p216/{nm}.npz'
    if f.is_file(): return
    P=np.concatenate([pl(list(S[a:a+128]),list(ex.map(img,range(a,min(a+128,len(S))))))[:,[30,49]] for a in range(0,len(S),128)]); np.savez(f,P=((P-st['action_mean'])/st['action_std']).astype(np.float16),x=((pl.empty_pattern.apply(S.astype(float))-st['action_mean'])/st['action_std']).astype(np.float32),S=S[:,[7,16]])
if kind=='demo':
    for s in ('test','eval'):
        c=dict(load_demos(DS,s))
        for j,e in enumerate(demo_episodes(DS,s)):
            if j%n==i: go('demo__'+e['name'],c[f"{s}/{e['name']}"].astype(np.float32),e['img'])
else:
    for r in list(pd.read_csv(OWN/'out/holds.csv').run)[i::n]:
        p=R/'output/online'/r; q=pd.read_csv(p/'inference.csv',usecols=['step']).step.to_numpy(); go('real__'+r,np.load(OWN/f'cache/state_{r}.npy'),lambda t,p=p,q=q:cv2.cvtColor(cv2.imread(str(p/'inputs'/f'{int(q[t]):06d}.png')),cv2.COLOR_BGR2RGB))
