"""rebuilt plain average of the plans (tactile, untouched by the gripper rule) against the logged predicted_*"""
import numpy as np,pandas as pd; from pathlib import Path
ME=Path(__file__).resolve().parent; R=ME.parents[1]; s=np.load(R/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/dataset_stats.npz')
for r in ('m4r2bin_m4r2_trial_5cm_01','m4r2bin_m4r2_trial_15cm_05','m4bin_normal_10cm_03'):
    P=np.load(ME/f'cache/real__eval_{r}.npz')['P'].astype(float); d=pd.read_csv(R/f'output/online/eval_{r}/inference.csv',usecols=[f'predicted_{i}' for i in range(216)]).to_numpy(); e=[]
    for t in range(0,200):
        q=np.arange(max(0,t-49),t+1); w=np.exp(-.01*np.arange(len(q))); e.append((w@P[q,t-q]/w.sum())[36:]-((d[t]-s['action_mean'])/s['action_std'])[36:])
    print(r,'tactile rebuild error (action SD): median %.4f max %.4f'%(np.median(np.abs(e)),np.abs(e).max()))
