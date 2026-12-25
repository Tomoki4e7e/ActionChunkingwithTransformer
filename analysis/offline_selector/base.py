"""Shared paths, limits and guards. All work stops if the robot controller starts or free disk falls below 5 GB."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'4')
import sys, shutil, subprocess; from pathlib import Path
import numpy as np, pandas as pd
ME=Path(__file__).resolve().parent; R=ME.parents[1]; OUT=ME/'out'; CACHE=ME/'cache'; AUD=R/'analysis/rl_data_audit/out'; ONLINE=R/'output/online'
DATA=R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'; CK=R/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt'
sys.path[:0]=[str(R/'src'),str(R/'analysis/miss_regrasp_eval')]
ARMS=np.r_[0:7,9:16]; W={'L':7,'R':16}; TAC={'L':slice(126,216),'R':slice(36,126)}; NONE=10**6
def guard():
    if subprocess.run(['pgrep','-f','^[^ ]*python[^ ]* .*rt_control'],capture_output=True).returncode==0: sys.exit('rt_control is running: stopped')
    if shutil.disk_usage(ME).free<5*2**30: sys.exit('less than 5 GB free: stopped')
def usable():
    """the usable runs of the audit: executed, after the joint_6 fix, >= 200 steps, all images there"""
    l=pd.read_csv(AUD/'labels.csv',low_memory=False); return l[l.j6&(l.execute==True)&(l.steps>=200)&(l.images==l.steps)].copy()
