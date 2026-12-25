"""Joint-only closed loop on unseen demos (test split, every 2nd episode) to look for stalls of 'newest plan only' (owner's question 2026-12-23). APPROXIMATE:
image, torque and touch come from the demo frame whose arm pose is nearest to the simulated pose (search -3..+40 frames around the last one, so it can stay put; +8 made even the setting that works on the robot get stuck);
the arm follows commands with the response fitted on today's robot runs (dyn.npz) or perfectly (lag=0). Arms only: the gripper state is the demo frame's.
  approach: from frame 0, target = the first close of the demo; pull: from 10 frames after both hands closed, target = 80 frames later.
usage: stall.py <m4|m13> <lag 0|1> rules...   raw = newest plan, action 0; laK = newest plan, action K; adK = play K actions, then re-plan; lastK = mean of the newest K; ens = k .01 over 50; nX = same with k = -X (newest first)
-> out/stall_<model>_<lag><TAG>.csv"""
import sys; from pathlib import Path; sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'arm_hold_on_miss')]
from common import *
from rule import Tas, PAT
ME=Path(__file__).resolve().parent/'out'
import time, torch; torch.set_num_threads(4)
from regrasp_reach_eval import Planner, demo_episodes
import modality_split_act as MS
from collections import deque
m,lag,rules=sys.argv[1],int(sys.argv[2]),sys.argv[3:]
CK={'m4':ROOT/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt','m13':ROOT/'log/sock_v4/off_nogeom_noattn_handsplit/20261223_0721_38/policy_epoch_16000_seed_0.ckpt'}
pl=Planner(CK[m],'cpu'); net=pl.model
if m=='m13':
    while not hasattr(net,'transformer'): net=net.model
    if not hasattr(net,'_modality_split'): MS.install(net)
A=np.r_[0:7,9:16]; p=np.load(OUT/'dyn.npz')['p']; rms=lambda v:np.rad2deg(np.sqrt((v**2).mean(-1)))
eps=list(demo_episodes(DATA,'test'))[::int(os.environ.get('SKIP','2'))]; R_=[]
for e in eps:
    S=e['S']; cl=[np.flatnonzero(S[:,w]<.025) for w in (7,16)]
    if not all(len(c) for c in cl): continue
    first=min(c[0] for c in cl); both=max(c[0] for c in cl)+10
    for sc,a,b,N in (('approach',0,int(first),2*int(first)+60),('pull',int(both),int(min(both+80,len(S)-1)),220)):
        if b-a<20: continue
        for q in rules: R_.append(dict(e=e,sc=sc,a=a,b=b,N=min(N,320),q=q,s=a,x=S[a,A].astype(float),v=np.zeros(14),hist=deque(maxlen=50),pend=[],X=[],C=[],F=[],sel=Tas(int(q[3:]),PAT.apply(S[:5].astype(np.float64)).mean(0)[18:]) if q[:3]=='tas' else None))
print(len(R_),'rollouts',flush=True); t0=time.time(); k=0
while True:
    act=[r for r in R_ if k<r['N'] and not r.get('done')]
    if not act: break
    need=[r for r in act if not (r['q'][:2]=='ad' and r['pend'])]
    for i in range(0,len(need),8):
        B=need[i:i+8]; X=[]
        for r in B: z=r['e']['S'][r['s']].copy(); z[A]=r['x']; X.append(z)
        full=pl(X,[r['e']['img'](int(r['s'])) for r in B])[...,:18].astype(float); out=full[...,A]
        for r,zz,ff in zip(B,X,full): r['z'],r['full']=zz,ff
        for r,c in zip(B,out): r['hist'].append((k,c)); r['pend']=list(c[:int(r['q'][2:])]) if r['q'][:2]=='ad' else []
    for r in act:
        q=r['q']; h=r['hist']; new=h[-1][1]
        if q=='raw': c=new[0]
        elif q[:2]=='la' and q[:4]!='last': c=new[int(q[2:])]
        elif q[:2]=='ad': c=r['pend'].pop(0)
        elif q[:4]=='last': c=np.mean([y[k-t] for t,y in list(h)[-int(q[4:]):]],0)
        elif q[0]=='f': n=min(int(q[1:]),len(h)-1); c=h[-1-n][1][n]
        elif q[:3]=='tas':
            c=r['sel'](r['full'],r['z'])[A]
        else: w=np.exp((float(q[1:]) if q[0]=='n' else -.01)*np.arange(len(h))); c=w@np.array([y[k-t] for t,y in h])/w.sum()
        if lag: d=p[:,0]*(c-r['x'])+p[:,1]*r['v']+p[:,2]
        else: d=c-r['x']
        r['x']=r['x']+d; r['v']=d; r['X'].append(r['x'].copy()); r['C'].append(c)
        S=r['e']['S']; lo,hi=max(r['a'],r['s']-3),min(len(S)-1,r['s']+40); r['s']=lo+int(np.argmin(((S[lo:hi+1][:,A]-r['x'])**2).sum(1))); r['F'].append(r['s'])
        if r['s']>=r['b']+15: r['done']=True
    k+=1
    if k%40==0: print(k,len(act),[(r['sc'][0]+r['q'],r['s']-r['a'],r['b']-r['a'],round(float(rms(r['x']-r['e']['S'][r['b'],A])),1)) for r in R_[:6]],round(time.time()-t0),flush=True)
rows=[]
for r in R_:
    S=r['e']['S']; X=np.array(r['X']); F=np.array(r['F']); C=np.array(r['C']); n=r['b']-r['a']; hit=np.flatnonzero(F>=r['b']-5)
    path=S[r['a']:r['b']+1,:][:,A].astype(float); tot=rms(path[-1]-path[0]); dist=rms(X-path[-1]); end=len(X) if not len(hit) else hit[0]+1
    mv=[rms(X[t+30]-X[t]) for t in range(0,max(end-30,0))]
    rows.append(dict(ep=r['e']['name'],sc=r['sc'],rule=r['q'],demo_steps=n,reached=len(hit)>0,time_ratio=(hit[0]+1)/(n-5) if len(hit) else np.nan,frac=(F.max()-r['a'])/n,best=dist.min(),start=tot,
      still=int(np.sum(np.array(mv)<.5)),at_demo_time=(F[min(n,len(F))-1]-r['a'])/n,jump=np.rad2deg(np.abs(np.diff(C[:end],axis=0)).max()) if end>1 else np.nan))
d=pd.DataFrame(rows); d.to_csv(ME/f"stall_{m}_{lag}{os.environ.get('TAG','')}.csv",index=False,float_format='%.4g')
print(d.groupby(['sc','rule']).agg(n=('ep','size'),reached=('reached','sum'),time_ratio=('time_ratio','median'),frac=('frac','median'),at_demo_time=('at_demo_time','median'),start=('start','median'),best=('best','median'),still=('still','median'),still_eps=('still',lambda x:(x>0).sum()),jump95=('jump',lambda x:x.quantile(.95))).round(2).to_string())
