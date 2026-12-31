"""手順0: 切り替えは効いていたか。newest plan は記録にないので average と switched と command を比べる -> out/step0.csv"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path
ME=Path(__file__).resolve().parent; R=ME.parents[1]; sys.path.insert(0,str(R/'analysis/real_1224/ensemble_cause'))
from common import pos; import pandas as pd,numpy as np
A=pd.read_csv(ME/'out/attempts_1229.csv')
for r in sorted((R/'output/online').glob('eval_m4hs_switch*')):
    s=pd.read_csv(r/'switch.csv',dtype={'keys':str,'changed':str}); d=pd.read_csv(r/'inference.csv',usecols=['step']+[f'observed_{i}' for i in range(18)]).set_index('step'); s=s[s.step.isin(d.index)].reset_index(drop=True); q=d.loc[s.step].to_numpy()
    P={n:pos(s[[f'{n}_{i}' for i in range(9,16)]].to_numpy()) for n in ('average','switched','command')}; H=pos(q[:,9:16]); g=q[:,16]; k=s.changed.fillna('')
    print('\n',r.name,'steps',len(s),'keys',[(int(a),b,'R閉' if g[i]<.025 else 'R開','L閉' if q[i,7]<.025 else 'L開') for i,(a,b) in enumerate(zip(s.step,k)) if b],'all pressed',[(int(a),b) for a,b in zip(s.step,s['keys'].fillna('')) if b])
    on=s.on.to_numpy()>0
    if on.any():
        c=np.linalg.norm(P['command']-P['switched'],axis=1); a=np.linalg.norm(P['switched']-P['average'],axis=1)
        print(f'  on steps {on.sum()}, mean plan age {s.mean_age[on].median():.1f}; |switched-average| R mm median {np.median(a[on]):.1f} p90 {np.percentile(a[on],90):.1f}; capped steps {(s.capped_joints[on]>0).sum()}, delay by cap mm max {c[on].max():.1f}')
        print('  R gripper planned width under switch while open: min %.1f mm'%(1000*s.switched_16[on&(g>.035)].min() if (on&(g>.035)).any() else np.nan),'| average width min %.1f'%(1000*s.average_16[on&(g>.035)].min() if (on&(g>.035)).any() else np.nan))
    for _,x in A[(A.run==r.name)&(A.side=='R')].iterrows():
        t=int(x.close); w=slice(max(t-5,0),t+1); print(f'  R close {t} {x.label}: switch on {int(on[w].sum())}/6 steps, level {s.level[t]:.1f}, cap delay {np.linalg.norm(P["command"][w]-P["switched"][w],axis=1).max():.1f} mm if on; switched-average x {np.mean(P["switched"][w,0]-P["average"][w,0]):+.1f}; hand x {H[t,0]:.0f}, command x {P["command"][t,0]:.0f}; hand moved in last 20 steps {np.linalg.norm(H[t]-H[max(t-20,0)]):.0f} mm')
