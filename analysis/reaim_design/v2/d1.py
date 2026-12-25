"""D1 (README stage 3b): oracle.py + control.py of analysis/rl_data_audit on the plans of another checkpoint, same runs and frames. Nothing there is written.
d1.py infer <name> <ckpt> | d1.py score <name>   -> d1/<name>/"""
import sys; from pathlib import Path
V=Path(__file__).resolve().parent; R=V.parents[2]; A=R/'analysis/rl_data_audit'; mode,name=sys.argv[1:3]; D=V/'d1'/name; (D/'cache').mkdir(parents=True,exist_ok=True); (D/'out').mkdir(exist_ok=True); DM=R/'analysis/arm_hold_on_miss/out/dense_m4'
if mode=='infer':
    sys.path.insert(0,str(R/'src')); import os,numpy as np,torch; torch.set_num_threads(4)
    from regrasp_reach_eval import Planner,demo_episodes,real_episodes
    BS=int(os.environ.get('BATCH',32)); pl=Planner(sys.argv[3],os.environ.get('DEVICE','cuda')); demos={e['name']:e for s in ('test','eval') for e in demo_episodes(R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb',s)}
    for f in sorted((A/'cache').glob('*.npz'))+sorted(DM.glob('*.npz')):
        real=f.parent==DM or f.name.startswith('real__'); r='eval_'+f.stem if f.parent==DM else f.stem.split('__',1)[1]; g=D/'cache'/(f'real__{r}.npz' if real else f.name)
        if g.is_file(): continue
        t=np.load(f)['t']; e=next(real_episodes(str(R/f'output/online/{r}'),1)) if real else demos[r]
        p=np.concatenate([pl(list(e['S'][t[a:a+BS]]),[e['img'](int(i)) for i in t[a:a+BS]])[...,:18] for a in range(0,len(t),BS)]).astype(np.float32); np.savez(g,t=t,p=p,S=e['S'])
    print('done'); sys.exit()
import shutil
for f in ('closes_all.csv','labels.csv','distance.csv'): shutil.copy(A/'out'/f,D/'out'/f)
s=(A/'oracle.py').read_text(); a="OUT=ME/'out'"; assert s.count(a)==1; s=s.replace(a,"ME=D_; OUT=ME/'out'").replace("analysis/arm_hold_on_miss/out/dense_m4","nonexistent" if name!='m4' else "analysis/arm_hold_on_miss/out/dense_m4")
if name=='m4':
    for f in (A/'cache').glob('*.npz'):
        if not (D/'cache'/f.name).exists(): (D/'cache'/f.name).symlink_to(f)
sys.path.insert(0,str(A)); ns=dict(__file__=str(A/'oracle.py'),__name__='o',D_=D); exec(compile(s,'oracle','exec'),ns)
c=(A/'control.py').read_text().split('from oracle import *')[1].split("t=[f\"robot")[0]; exec(compile(c,'control','exec'),ns); o=ns['o']; import numpy as np
r=np.random.default_rng(0); o['d']=o.hit.astype(float)-o.chance; T=[]
for nm,q in (('first misses',o[o.n==1]),('later',o[o.n>1])):
    G=[x.d.values for _,x in q.groupby('run')]; b=[np.concatenate([G[i] for i in r.integers(0,len(G),len(G))]).mean() for _ in range(2000)]; T.append(f'{name} {nm}: n {len(q)} hit {int(q.hit.sum())} chance {q.chance.sum():.1f}; hit - chance per miss {q.d.mean():+.2f} [{np.percentile(b,2.5):+.2f}, {np.percentile(b,97.5):+.2f}]')
print('\n'.join(T)); (D/'out/d1.txt').write_text('\n'.join(T))
