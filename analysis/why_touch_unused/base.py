"""共通: モデルの読み込みと計画の計算"""
import sys,os; sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='3'
from pathlib import Path
WY=Path(__file__).resolve().parent; R=WY.parents[1]; sys.path[:0]=[str(R/'src'),str(R/'analysis/modality_gate'),str(R/'analysis/real_1224/ensemble_cause')]; os.chdir(R)
import numpy as np,pandas as pd,torch; torch.set_num_threads(3)
import arm_touch_act as AF,eval_act; from tactile_empty_pattern import checkpoint_pattern; from common import pos,RA
L='log/sock_v4/off_nogeom_noattn'; CK={'④':L+'/20261222_0027_24','⑬':L+'_handsplit/20261223_0721_38','①pc4':L+'_armtouch_pc4/20261231_0308_11','②s1':L+'_armtouch_s1/20261231_0308_11'}
class Mod:
    def __init__(s,n,file='policy_epoch_16000_seed_0.ckpt'):
        c=(R/CK[n]/file).resolve(); s.arm=c.with_name(AF.MARKER).is_file(); s.F=None
        if s.arm: s.m,cfg,s.F=AF.load_arm_touch_policy(c,'cuda:0')
        else: s.m,cfg,_=eval_act.load_policy(c,'cuda:0',state_transform=True)
        z=np.load(c.with_name('dataset_stats.npz')); s.s={k:z[k].astype(np.float32) for k in ('qpos_mean','qpos_std','action_mean','action_std')}; s.EP=checkpoint_pattern(c.parent,cfg)
    def __call__(s,S,I,C,ix=None):
        q=((s.EP.apply(S)-s.s['qpos_mean'])/s.s['qpos_std']).astype(np.float32); q=np.concatenate([q,s.F.encode(C)],1) if s.arm else q; ix=np.arange(len(S)) if ix is None else ix; o=[]
        with torch.inference_mode():
            for b in range(0,len(q),128): x=torch.from_numpy(np.asarray(I[ix[b:b+128]])).permute(0,3,1,2).float().div(255).cuda()[:,None]; o.append((s.m(torch.as_tensor(q[b:b+128],device='cuda'),x).cpu().numpy()*s.s['action_std']+s.s['action_mean'])[...,:18])
        return np.concatenate(o)
def ci(x,run,p=2):
    g=pd.DataFrame({'x':x,'r':run}).groupby('r').x.mean().to_numpy(); i=np.random.default_rng(0).integers(0,len(g),(2000,len(g))); v=g[i].mean(1); return f'{g.mean():.{p}f} [{np.percentile(v,2.5):.{p}f},{np.percentile(v,97.5):.{p}f}]'
