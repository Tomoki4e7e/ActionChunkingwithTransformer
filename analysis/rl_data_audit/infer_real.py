"""④'s plans on recorded robot frames, CPU, 2 threads. ④'s own 17 runs: every step. Earlier binary-gripper runs with a natural empty first close: c-50..c+62 of that close. -> cache/real__<run>.npz (t, p)
Then check: averaged plans of the logged checkpoint reproduce predicted_* (first 60 steps, one run per checkpoint) -> out/replay_check.txt"""
import sys; sys.argv=['infer.py','real']
from infer import *
import pandas as pd
O=R/'output/online'; OUT=C.parent/'out'
l=pd.read_csv(OUT/'labels.csv'); c=pd.read_csv(OUT/'closes_all.csv'); E=lambda r:next(real_episodes(str(O/r),1))
for r in l.run[l.run.str.contains('eval_m4')]: e=E(r); go(e,np.arange(len(e['S'])))
q=l[l.j6&~l.staged&(l.binary==True)&~l.run.str.contains('eval_m')]; m=c[c.run.isin(q.run)&(c.n==1)&c.label.isin(['empty','none'])]; print(len(m),'natural first misses in',m.run.nunique(),'runs')
for r,g in ([] if 'check' in __import__('os').environ else m.groupby('run')):
    e=E(r); need=np.zeros(len(e['S']),bool)
    for k in g.close: need[max(0,k-50):k+62]=True
    go(e,np.flatnonzero(need))
rows=[]
for ck,g in l.groupby('ckpt'):
    if 'handsplit' in ck: continue       # needs the split decoder; checked before (real_m4_m13_1223/replay.txt, 0.0 deg)
    p=Planner(R/ck,'cpu')
    for r in g[g.gw.isna()&(g.w==.01)].run.iloc[[len(g)//4]]:
        e=E(r); t=np.arange(64); f=None if p.residual is None else p.features(e,None)
        P=np.concatenate([p(list(e['S'][a:a+8]),[e['img'](int(i)) for i in t[a:a+8]],None if f is None else list(f[a:a+8]))[...,:18] for a in range(0,64,8)]); d=pd.read_csv(O/r/'inference.csv',nrows=60)[[f'predicted_{i}' for i in range(18)]].to_numpy(); mx=0
        for k in range(60):
            a=np.arange(max(0,k-49),k+1); w=np.exp(-.01*np.arange(len(a))); mx=max(mx,np.rad2deg(np.abs(w@P[a,k-a]/w.sum()-d[k])[[*range(7),*range(9,16)]]).max())
        rows.append((ck.split('sock_v4/')[1][-70:],r,mx)); print(rows[-1],flush=True)
(OUT/'replay_check.txt').write_text('\n'.join(map(str,rows)))
