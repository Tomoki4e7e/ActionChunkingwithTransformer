"""python predict.py 名前=チェックポイント ... -> out/pred_<名前>.npz"""
import sys,os; sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
from pathlib import Path
AT=Path(__file__).resolve().parent; R=AT.parents[1]; sys.path[:0]=[str(R/'src'),str(R/'analysis/modality_gate')]; os.chdir(R)
import numpy as np,torch,pandas as pd; torch.set_num_threads(2)
import arm_touch_act as AF,eval_act; from tactile_empty_pattern import checkpoint_pattern
S=np.load(AT/'out/cache_S.npy'); I=np.load(AT/'out/cache_I.npy',mmap_mode='r'); C=np.load(AT/'out/cache_C.npy'); ix=pd.read_csv(AT/'out/meta.csv').i.to_numpy()
for a in sys.argv[1:]:
    n,c=a.split('='); c=(R/c).resolve(); arm=c.with_name(AF.MARKER).is_file()
    if arm: m,cfg,F=AF.load_arm_touch_policy(c,'cuda:0')
    else: m,cfg,_=eval_act.load_policy(c,'cuda:0',state_transform=True)
    z=np.load(c.with_name('dataset_stats.npz')); s={k:z[k].astype(np.float32) for k in ('qpos_mean','qpos_std','action_mean','action_std')}; q=(checkpoint_pattern(c.parent,cfg).apply(S)-s['qpos_mean'])/s['qpos_std']
    if arm: q=np.concatenate([q,F.encode(C)],1)
    o=[]
    with torch.inference_mode():
        for b in range(0,len(q),128): x=torch.from_numpy(I[ix[b:b+128]]).permute(0,3,1,2).float().div(255).cuda()[:,None]; o.append((m(torch.as_tensor(q[b:b+128],dtype=torch.float32,device='cuda'),x).cpu().numpy()*s['action_std']+s['action_mean'])[...,:18])
    np.savez(AT/f'out/pred_{n}.npz',p=np.concatenate(o).astype(np.float32)); print('済',n,flush=True); del m; torch.cuda.empty_cache()
