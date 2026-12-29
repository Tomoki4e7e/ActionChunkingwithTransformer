"""plans of the 12-24 model on the 40 unseen demos (right-hand and left-hand joints + widths only), inputs smoothed with past frames as on the robot -> cache/plans/<name>.npz   usage: demo_plans.py i n"""
import os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
from pathlib import Path; R=Path(__file__).resolve().parents[2]; OWN=Path(__file__).resolve().parent; os.chdir(R); sys.path.insert(0,str(R/'src'))
import numpy as np,torch; torch.set_num_threads(2)
from regrasp_reach_eval import Planner,demo_episodes; from residual_tactile import load_demos
DS='dataset/prepro_data/sock_regrasping_dataset_v4_rgb'; pl=Planner(R/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt','cuda:0')
for s in ('test','eval'):
    c=dict(load_demos(DS,s))
    for j,e in enumerate(demo_episodes(DS,s)):
        if j%int(sys.argv[2])!=int(sys.argv[1]): continue
        S=c[f"{s}/{e['name']}"].astype(np.float32); P=np.concatenate([pl(list(S[a:a+64]),[e['img'](t) for t in range(a,min(a+64,len(S)))])[...,:18] for a in range(0,len(S),64)]).astype(np.float32); np.savez(OWN/f"cache/plans/{e['name']}.npz",C=P,S=S)
