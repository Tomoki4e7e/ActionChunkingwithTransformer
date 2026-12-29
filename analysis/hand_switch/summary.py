"""What happened after every key 1: python analysis/hand_switch/summary.py [output/online/<run> ...]   (default: all runs with switch.csv)
Facts from the logs only. Whether the sock was held again is the person's label (table in docs/real_robot_handswitch.md)."""
import json,sys; from pathlib import Path; import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[2]; sys.path[:0]=[str(R/'analysis/real_1224/ensemble_cause')]
from common import pos
ARM=np.r_[0:7,9:16]
def summary(p):
    s=pd.read_csv(p/'switch.csv',dtype={'keys':str,'changed':str}); d=pd.read_csv(p/'inference.csv',usecols=['step','image_monotonic_s']+[f'observed_{i}' for i in range(18)]).set_index('step'); s=s[s.step.isin(d.index)].reset_index(drop=True); d=d.loc[s.step]
    q=d[[f'observed_{i}' for i in range(18)]].to_numpy(); z=(pos(q[:,:7],'L')[:,2]+pos(q[:,9:16],'R')[:,2])/2; c=s[[f'command_{i}' for i in range(18)]].to_numpy()[:,ARM]; j=json.loads((p/'run.json').read_text()); rows=[]
    ch=s.changed.fillna(''); on=np.flatnonzero(ch.str.contains('1')); off=np.flatnonzero(ch.str.contains('0'))
    for i,a in enumerate(on):
        b=next((x for x in off if x>a or (x==a and ch[a].endswith('0'))),None); end=on[i+1] if i+1<len(on) else len(s); r=dict(run=p.name,mode=j['switch_mode'],K=j['switch_weight'],key1=int(s.step[a]),key0=None if b is None else int(s.step[b]))
        for n,w in (('left',7),('right',16)):
            closed=q[a,w]<.025; o=next((x for x in range(a,end) if q[x,w]>.035),None) if closed else None; k=next((x for x in range(o,end) if q[x,w]<.025),None) if o is not None else None
            r[n]=('closed' if closed else 'open')+('' if not closed else ', stays closed' if o is None else f', opens after {o-a}'+('' if k is None else f', closes again after {k-a}'))
        r['height_mm +20/+50/+150']=' / '.join(f'{z[a+n]-z[a]:+.0f}' if a+n<min(end,len(z)) else '-' for n in (20,50,150)); r['capped_steps']=int((s.capped_joints[a:end]>0).sum()); r['max_change_deg']=round(float(np.rad2deg(np.abs(np.diff(c[a:end],axis=0))).max()),2) if end-a>1 else np.nan; rows.append(r)
    dt=np.diff(d.image_monotonic_s); print(f'{p.name}: {len(s)} steps, mode {j["switch_mode"]}, key 1 pressed {len(on)} times, median step {np.median(dt):.3f} s, gaps > 0.5 s: {(dt>.5).sum()}'); return rows
if __name__=='__main__':
    P=[Path(a) for a in sys.argv[1:]] or sorted(x.parent for x in (R/'output/online').glob('*/switch.csv')); t=pd.DataFrame([r for p in P for r in summary(p)])
    if len(t): print(t.to_string(index=False)); (R/'analysis/hand_switch/out').mkdir(exist_ok=True); t.to_csv(R/'analysis/hand_switch/out/summary.csv',index=False)
