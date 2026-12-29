"""④'s full 216-d plans for every step (normalised, float16, GPU) -> cache/<src>__<name>.npz: P (T,50,216), S (T,216 raw observed), x (T,216 model input, normalised with ACTION stats), cut (segment id)
sets: real runs of ④; demo_c = 40 unseen demos smoothed with past frames only (as on the robot); demo_n = same with the training smoothing"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='4'
import sys; from pathlib import Path
import numpy as np,pandas as pd,torch; torch.set_num_threads(4)
R=Path(__file__).resolve().parents[2]; os.chdir(R); sys.path.insert(0,str(R/'src')); C=Path(__file__).resolve().parent/'cache'; C.mkdir(exist_ok=True)
from regrasp_reach_eval import Planner,demo_episodes,real_episodes
from residual_tactile import load_demos
CK=R/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt'; pl=Planner(CK,'cuda:0'); st=pl.stats; DS='dataset/prepro_data/sock_regrasping_dataset_v4_rgb'
def go(tag,S,img,cut):
    f=C/f'{tag}.npz'
    if f.is_file(): return
    P=np.concatenate([(pl(list(S[a:a+64]),[img(t) for t in range(a,min(a+64,len(S)))])-st['action_mean'])/st['action_std'] for a in range(0,len(S),64)]).astype(np.float16)
    x=((pl.empty_pattern.apply(S.astype(np.float64))-st['action_mean'])/st['action_std']).astype(np.float32); np.savez(f,P=P,S=S,x=x,cut=cut); print(tag,P.shape,flush=True)
for s in ('test','eval'):
    caus=dict(load_demos(DS,s))
    for e in demo_episodes(DS,s):
        n=e['name']; T=len(e['S']); ('--n' in sys.argv) and go('demo_n__'+n,e['S'],e['img'],np.zeros(T,int)); go('demo_c__'+n,caus[f'{s}/{n}'].astype(np.float32),e['img'],np.zeros(T,int))
for e in real_episodes(str(R/'output/online/eval_m4*'),1):
    t=pd.read_csv(R/'output/online'/e['name']/'inference.csv',usecols=['image_monotonic_s']).to_numpy()[:,0]; go('real__'+e['name'],e['S'],e['img'],np.concatenate([[0],np.cumsum(np.diff(t)>1.)]))
