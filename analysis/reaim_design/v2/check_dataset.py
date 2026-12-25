"""Before training: the real training dataset with ④'s augmentations, old vs near shift -> out/check_dataset.txt"""
import sys; from pathlib import Path
R=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(R/'src'))
import numpy as np,torch,time; from dataclasses import replace
from utils import EpisodicDataset,get_norm_stats; from scene_shift import SceneShift,SceneShiftConfig; from scene_shift_near import NearSceneShift,NearShiftConfig,TOUCH
from tactile_empty_pattern import EmptyPattern; from tactile_augment import parse_tactile_aug; from imitate_episodes import parse_geometry
from rgb_augment import RGBAugmentConfig
D=str(R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'); E=EmptyPattern(str(R/'log/tactile_empty_pattern/both.npz')); st=get_norm_stats(D,E); L=[]
def pr(x): print(x,flush=True); L.append(str(x))
old=dict(np.load(R/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/dataset_stats.npz')); pr('statistics equal to ④: '+str(all(np.array_equal(old[k],st[k]) for k in ('qpos_mean','qpos_std','action_mean','action_std'))))
rgb=replace(parse_geometry('shift_x=4.9,shift_up=3.3,shift_down=3.3,rotate_deg=1.15,scale=0.979:1.021,anchor=0.5:0.5',None),p_shadow=.3)
def ds(sh,aug=True): return EpisodicDataset(D,['camera_right'],st,'train',50,rgb_aug=rgb if aug else False,mask_aug=aug,occlusion_aug=aug,tactile_aug=parse_tactile_aug('p=0.8,gain=1:1,taxel_sd=0,offset_scale=1.5'),scene_shift=sh,empty_pattern=E)
def get(d,i,s): np.random.seed(s); torch.manual_seed(s); import random; random.seed(s); return d[i]
near0=NearSceneShift(NearShiftConfig(p=0.),D); a,b=ds(SceneShift(SceneShiftConfig(p=0.),D)),ds(near0); old_p,new_p=a.scene_shift.plan,near0.plan
def quiet(d): d.scene_shift.plan=lambda *x,**k:None
quiet(a); quiet(b); pr('unshifted sample identical with old / near module (60 draws, all augmentations on): '+str(all(all(torch.equal(x,y) for x,y in zip(get(a,i%100,i),get(b,i%100,i))) for i in range(60))))
n=NearSceneShift(SceneShiftConfig(),D); n.preprocess=E.apply; d=ds(n); pr(f'config p {n.config.p} range {n.range} swing {n.config.p_swing}')
sh=[0,0,0,0]; dl=[]; t0=time.time(); plan=n.plan
def count(j,s,rng=np.random):
    q=plan(j,s,rng); sh[0]+=1
    if q: sh[1]+=1; sh[2]+=bool(q[2]['neutral']); D_=n.delay(q[0],q[2]['onset']); sh[3]+=D_>0; count.last=(j,s,q)
    else: count.last=None
    return q
n.plan=count; lev=[]; raw=ds(n,False); ok=True
for k in range(1500):
    o=get(raw,k%100,k)
    ok&=all(torch.isfinite(x.float()).all().item() for x in o); c=count.last
    if c and c[2][2]['neutral']:
        j,s,q=c; arm=list(q[2]['neutral'])[0]; x=o[1].numpy()*st['qpos_std']+st['qpos_mean']; bl=E.apply(np.asarray(j[:5],np.float64)).mean(0); ref=E.apply(np.asarray(j[s],np.float64)); t=TOUCH[arm]; off=(o[2][~o[3]].numpy()*st['action_std']+st['action_mean'])
        lev.append((np.abs(ref[t]-bl[t]).sum(),np.abs(x[t]-off[0][t]).sum(),np.linalg.norm(ref[t]-bl[t]),np.linalg.norm(x[t]-bl[t])))
pr(f'1500 draws: shifted {sh[1]}, near closing {sh[2]}, delayed {sh[3]}; all finite {ok}'); lev=np.array(lev); pr(f'near closing, median: recorded touch change {np.median(lev[:,2]):.0f} counts, after replacement {np.median(lev[:,3]):.0f} (offset augmentation included); input vs first touch target differs by {np.median(lev[:,1]):.1f}')
t0=time.time(); [get(d,k%100,k) for k in range(150)]; pr(f'{(time.time()-t0)/150*1e3:.0f} ms / sample'); (Path(__file__).parent/'out/check_dataset.txt').write_text('\n'.join(L))
