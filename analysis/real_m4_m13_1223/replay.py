"""Open-loop replay on CPU: every recorded frame (own observation and image) of the 10/15 cm runs up to the first left close + 30 through (4) and (13).
-> out/replay/<run>_<model>.npy (T, 50, 18), rad / m"""
import sys,time
from common import *
import torch;torch.set_num_threads(4)
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'analysis/modality_gate'),str(ROOT/'analysis/progress_act')]
from regrasp_reach_eval import Planner,real_episodes
import modality_split_act as MS
CK={'m4':ROOT/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt','m13':ROOT/'log/sock_v4/off_nogeom_noattn_handsplit/20261223_0721_38/policy_epoch_16000_seed_0.ckpt'}
(OUT/'replay').mkdir(exist_ok=True);R=pd.read_csv(OUT/'runs.csv');R=R[R.pos>=10]
for m in CK:
    pl=Planner(CK[m],'cpu')
    if m=='m13' and not hasattr(getattr(pl.model,'model',pl.model),'_modality_split'):
        net=pl.model
        while not hasattr(net,'transformer'): net=net.model
        if not hasattr(net,'_modality_split'): MS.install(net)
    for r in R.itertuples():
        f=OUT/'replay'/f'{r.run}_{m}.npy'
        if f.is_file(): continue
        e=next(real_episodes(str(ONLINE/f'eval_{r.run}')));T=min(r.Lc+30,len(e['S']));t0=time.time();o=[]
        for a in range(0,T,8):
            ts=range(a,min(a+8,T));o.append(pl(e['S'][list(ts)],[e['img'](t) for t in ts])[...,:18])
        np.save(f,np.concatenate(o).astype(np.float32));print(m,r.run,T,round(time.time()-t0,1),flush=True)
