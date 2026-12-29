"""④'s plans around the first closes of the 12-15..12-20 runs made without the gripper rule (other models' states): close-60..close+62 -> cache/old__<run>__<hand>.npz"""
import sys; from pathlib import Path
exec(open(Path(__file__).with_name('plans.py')).read().split("for s in ('test','eval')")[0])
l=pd.read_csv(R/'analysis/rl_data_audit/out/labels.csv'); c=pd.read_csv(R/'analysis/rl_data_audit/out/closes_all.csv')
q=l[l.j6&~l.staged&(l.binary==True)&~l.run.str.contains('eval_m')]; c=c[c.run.isin(q.run)&(c.n==1)]; print(len(q),'runs',len(c),'closes',c.groupby(['side','label']).size().to_dict(),flush=True)
for r,g in c.groupby('run'):
    e=next(real_episodes(str(R/'output/online'/r),1)); t=pd.read_csv(R/'output/online'/r/'inference.csv',usecols=['image_monotonic_s']).to_numpy()[:,0]; cut=np.concatenate([[0],np.cumsum(np.diff(t)>1.)])
    for k in g.itertuples():
        a=max(0,k.close-60); b=min(len(t),k.close+63); go(f'old__{r}__{k.side}',e['S'][a:b],lambda i,a=a:e['img'](i+a),cut[a:b])
