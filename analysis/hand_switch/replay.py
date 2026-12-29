"""Choice of K on recorded runs of ④ (README). The program's own step code, fed with the stored plans; no model, no robot.
The recorded hand moved by the command of that day, so this shows commands, not recoveries."""
import sys; from pathlib import Path; from collections import deque; from types import SimpleNamespace
R=Path(__file__).resolve().parents[2]; sys.path[:0]=[str(R/'src'),str(R/'analysis/real_1224/ensemble_cause')]
import os; os.chdir(R)
import numpy as np,pandas as pd
from common import pos
from rt_control_ACT_handswitch import HandSwitchPolicy,ARMS
OUT=R/'analysis/hand_switch/out'; ENS=R/'analysis/real_1224/ensemble_cause/out'; JEP=R/'analysis/jepa_rereach/cache'
COLS=[f'observed_{i}' for i in range(18)]
def plans(r):
    f=ENS/f'{r}.npz'; f=f if f.is_file() else JEP/f'{r}.npz'; return np.load(f)['C'].astype(float) if f.is_file() else None
def table(r): return pd.read_csv(R/'output/online'/r/'inference.csv',usecols=COLS+['step','image_monotonic_s']+[f'predicted_{i}' for i in range(18)])
class P(HandSwitchPolicy):
    def __init__(s,C,k,mode='switch',cap=2.,fade=5):
        s.temporal_agg,s.agg_steps,s.agg_weight,s.num_queries,s.gripper_agg_weight=True,1,.01,50,None
        s.gripper_from,s.gripper_closed,s.pending,s.chunks,s.time={}, {},deque(),deque(),0
        s.amean,s.astd=np.zeros(18),np.ones(18); s.C=C; s.options=SimpleNamespace(switch_weight=k,switch_fade=fade,switch_mode=mode,step_cap_deg=cap); s.set_up()
    _denormalize=staticmethod(np.array)
    def _query(s,rgb,state,t): return s.C[t],50
def go(r,k,press={},mode='switch',cap=2.):
    """press: {step: '1' or '0'} -> commands (T,18), policy rows"""
    C,d=plans(r),table(r); S=d[COLS].to_numpy(); cut=np.r_[False,np.diff(d.image_monotonic_s)>.5]; p=P(C,k,mode,cap); rows=[]
    p.log=SimpleNamespace(writerow=rows.append); out=[]
    for t in range(len(C)):
        if cut[t]: p.reset()
        p.keys=SimpleNamespace(poll=lambda:press.get(t,'')); out.append(p._ensemble_step(None,S[t],t)[1])
    return np.array(out),rows,d
if __name__=='__main__':
    L=[]; say=lambda s:(print(s,flush=True),L.append(s))
    e=pd.read_csv(R/'analysis/common_anomaly/out/events.csv'); e=e[e.run.str.startswith('eval_m4bin')]
    runs=[p.name for p in (R/'output/online').glob('eval_m4bin*') if plans(p.name) is not None]
    say(f'runs without the gripper rule: {len(runs)}')
    for r in runs[:10]:
        c,rows,d=go(r,.5); g=d[[f'predicted_{i}' for i in range(18)]].to_numpy(); q=np.rad2deg(np.abs(c-g)[:,ARMS]).max(1)
        c2,_,_=go(r,.5,{100:'1',150:'0'},'record'); say(f'  {r} no key v logged command: median {np.median(q):.4f} p99 {np.percentile(q,99):.3f} max {q.max():.3f} deg, capped steps {sum(x[9]>0 for x in rows)}/{len(rows)}; record mode identical {np.array_equal(c,c2)}')
    say(e.groupby('kind').size().to_string())
    for kind in ('miss R','miss L','slip'):
        E=e[(e.kind==kind)&e.run.isin(runs)]
        for k in (.1,.2,.3,.5,1.,np.inf):
            op,big,mx,shake,n=[],0,[],[],0
            for x in E.itertuples():
                w=16 if kind=='miss R' else 7; w=[7,16] if kind=='slip' else [w]; T=len(plans(x.run)); a=x.t+10
                if a+21>=min(T,x.end+21): continue
                c,rows,d=go(x.run,k,{a:'1'},cap=2.); cu=np.array([z[10+18:10+36] for z in rows]); s=slice(a,min(a+40,x.end))
                hit=[np.flatnonzero(c[a:a+21,j]>.035) for j in w]; hit=min([h[0] for h in hit if len(h)],default=None); op.append(hit)
                ch=np.rad2deg(np.abs(np.diff(cu[s][:,ARMS],axis=0))).max(1); big+=(ch>2).sum(); n+=len(ch); mx.append(ch.max())
                p=pos(cu[s][:,9:16],'R'); shake.append(np.linalg.norm(np.diff(p,2,axis=0),axis=1).mean())
            if op: say(f'{kind} K={k}: opens within 20 steps {sum(o is not None for o in op)}/{len(op)}, median {np.median([o for o in op if o is not None] or [np.nan]):.0f} steps | uncapped change >2 deg on {100*big/n:.1f} % of steps, max {max(mx):.1f} | right-hand shake {np.mean(shake):.2f} mm')
    (OUT/'replay.txt').write_text('\n'.join(L)+'\n')
