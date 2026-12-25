import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'4')
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; OUT=HERE/'out'; REAL=ROOT/'analysis/real_m4_m13_1223/out'; ONLINE=ROOT/'output/online'
DATA=ROOT/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'
sys.path.insert(0,str(ROOT/'src'))
ARM={'L':slice(0,7),'R':slice(9,16)}; W={'L':7,'R':16}; TAC={'L':slice(126,216),'R':slice(36,126)}
def closes():
    c=pd.read_csv(REAL/'closes.csv'); c.loc[c.run.str.startswith('m13bin_normal_5cm_02')&(c.side=='R')&(c.n==1),'label']='grasp'
    return c[(c.n==1)&c.label.isin(['empty','grasp'])].reset_index(drop=True)
