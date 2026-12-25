"""Where does the 6-10 mm 'record further up the leg than the newest plan' come from (exploratory)? Right closes of the 12-24 runs, mean over the last 5 plans before the close:
 A newest plan at the time of the close | B command sent at the step before the close | C measured pose at the close.  C-A = (B-A: averaging) + (C-B: tracking).
Baseline: demos of the test split, C-A only (no averaging, no controller). Up the leg = +x, mm. -> out/split.txt"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import sys; from pathlib import Path
R=Path(__file__).resolve().parents[2]; sys.path[:0]=[str(R/'analysis/real_1224/regrasp')]
from table import *; from regrasp_reach_eval import Planner; ME=Path(__file__).resolve().parent
def pos(q): b=fk.base('R',q)[0]; return 1000*(b[:3,:3]@np.array([.181,0,-.04])+b[:3,3])
pl=Planner(str(R/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt'),'cuda:0'); c=[f'observed_{i}' for i in range(216)]; J=[f'right_arm/joint_{i}' for i in range(1,8)]; rng=np.random.default_rng(0); rows=[]
def run(name,S,img,cmd,src):
    for i,(t,e,_,lab,_,_) in enumerate(closes(S,'R')):
        ts=list(range(t-6,t-1)); 
        if t<40 or lab not in('grasp','empty'): continue
        C=pl([S[k].astype(np.float32) for k in ts],[img(k) for k in ts]); A=np.mean([pos(ch[t-k-1,ARM['R']]) for k,ch in zip(ts,C)],0); X=pos(S[t,ARM['R']]); r=dict(src=src,run=name,kind='first' if i==0 else 're-close',lab=lab,total=(X-A)[0],tz=(X-A)[2])
        if cmd is not None: B=pos(cmd[t-1]); r.update(avg=(B-A)[0],track=(X-B)[0],trackz=(X-B)[2],avgz=(B-A)[2])
        rows.append(r)
for p in sorted((R/'output/online').glob('eval_m4r2bin_m4r2_trial_*')):
    d=pd.read_csv(p/'inference.csv',usecols=c+J); run(p.name,d[c].to_numpy(),lambda k,p=p: cv2.cvtColor(cv2.imread(str(p/'inputs'/f'{k:06d}.png')),cv2.COLOR_BGR2RGB),d[J].to_numpy(),'12-24')
for sp in ('train','test'):
    for e in list(demo_episodes(R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb',sp))[:40]: run(e['name'],np.asarray(e['S']).astype(float),lambda k,e=e: np.asarray(e['img'](k)),None,'demo '+sp)
d=pd.DataFrame(rows); d.to_csv(ME/'out/split.csv',index=False,float_format='%.4g'); o=[]
def b(x): x=x.dropna().to_numpy(); m=[rng.choice(x,len(x)).mean() for _ in range(4000)]; return f'{x.mean():+.1f} [{np.percentile(m,2.5):+.1f},{np.percentile(m,97.5):+.1f}]'
for k,g in d.groupby(['src','kind','lab']):
    m=g.groupby('run')[[x for x in ('total','avg','track','tz','avgz','trackz')]].mean(); o.append(f'{k} runs {len(m)}: record-plan {b(m.total)}'+(f' = averaging {b(m.avg)} + tracking {b(m.track)}; height: record-plan {b(m.tz)}, averaging {b(m.avgz)}, tracking {b(m.trackz)}' if m.avg.notna().any() else f'; height {b(m.tz)}'))
t='\n'.join(o); print(t); (ME/'out/split.txt').write_text(t+'\n')
