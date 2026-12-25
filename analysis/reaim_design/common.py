import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'4')
import sys; from pathlib import Path
import numpy as np, pandas as pd, cv2; cv2.setNumThreads(2)
R=Path(__file__).resolve().parents[2]; ME=Path(__file__).resolve().parent; OUT=ME/'out'; DATA=R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'; AUD=R/'analysis/rl_data_audit/out'
sys.path[:0]=[str(R/'src'),str(R/'analysis/reaim_diagnosis'),str(R/'analysis/progress_act')]
ARM={'L':slice(0,7),'R':slice(9,16)}; W={'L':7,'R':16}; TAC={'L':slice(126,216),'R':slice(36,126)}; SD={'L':'left','R':'right'}; OTH={'L':'R','R':'L'}
F=dict(np.load(DATA/'scene_shift_fit.npz')); J={s:F[f'J_{SD[s]}'] for s in 'LR'}; K={s:F[f'K_{SD[s]}'] for s in 'LR'}; B={s:F[f'b_{SD[s]}'] for s in 'LR'}
CK=R/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt'
def px(s,q): return np.asarray(q)[...,ARM[s]]@J[s].T+B[s]
def episodes(split):
    """demos with masks: dict name, S, img(t), masks(t)"""
    import csv; d=DATA/split; st=np.load(d/'robot_states.npy',mmap_mode='r'); im=np.load(d/'camera_right.npy',mmap_mode='r'); L=np.diff(np.load(d/'episode_end.npy'),prepend=0)
    m={k:np.load(d/f'camera_right_{f}.packbits.npy',mmap_mode='r') for k,f in dict(garment='sock',body='foot',robot='robot',gripper='gripper').items()}
    for i,e in enumerate(csv.DictReader((d/'episodes.csv').open())):
        yield dict(split=split,name=e['episode'],i=i,S=np.asarray(st[i,:L[i]],np.float32),img=lambda t,i=i:np.asarray(im[i,t]),masks=lambda t,i=i:{k:np.unpackbits(np.asarray(v[i,t]),axis=-1)[:,:320].astype(bool) for k,v in m.items()})
def real_state(run): return pd.read_csv(R/f'output/online/{run}/inference.csv',usecols=[f'observed_{i}' for i in range(216)])[[f'observed_{i}' for i in range(216)]].to_numpy(np.float32)
def real_img(run,t): return cv2.imread(str(R/f'output/online/{run}/inputs/{t:06d}.png'))   # BGR
def boot(d,col,grp,f=np.median,n=2000,seed=0):
    """statistic with 95 % interval, resampling groups"""
    d=d[[col,grp]].dropna(); g=[x.to_numpy() for _,x in d.groupby(grp)[col]]
    if len(g)<3: return (f(np.concatenate(g)) if g else np.nan,np.nan,np.nan)
    r=np.random.default_rng(seed); v=[f(np.concatenate([g[i] for i in r.integers(0,len(g),len(g))])) for _ in range(n)]; return (f(np.concatenate(g)),*np.percentile(v,[2.5,97.5]))
