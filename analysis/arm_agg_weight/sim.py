"""Both arms simulated with the robot's fitted response (arm_hold_on_miss/out/dyn.npz), commands from the REAL program code (rt_control_ACT_armagg.ArmAggPolicy). Pictures, touch, torque and gripper widths as recorded, so a
hand that lags or leads is not visible to the model. Scenes: start -> first closes (50 runs); first right miss -> next re-close (19 runs); first right true grasp -> 50 steps later. -> out/sim.csv, out/sim.txt"""
import sys; from pathlib import Path
R=Path(__file__).resolve().parents[2]; ME=Path(__file__).resolve().parent; sys.path[:0]=[str(R/'analysis/real_1224/ensemble_cause'),str(R/'src')]
from common import *; import cv2; cv2.setNumThreads(2); from collections import deque
from regrasp_reach_eval import Planner; from replay import CK; import rt_control_ACT_armagg as prog
A=np.r_[0:7,9:16]; KS=[None,0.,.02,.03,.05,.07,.1]; Z=R/'analysis/real_1224/ensemble_cause/out'; p=np.load(R/'analysis/arm_hold_on_miss/out/dyn.npz')['p']; c=[f'observed_{i}' for i in range(216)]
class Pol(prog.ArmAggPolicy):
    def __init__(s,k,chunks,t):
        s.temporal_agg,s.agg_steps,s.agg_weight,s.num_queries=True,1,.01,50; s.gripper_agg_weight,s.gripper_from,s.gripper_closed=1.,{},{}; s.gripper_fade=10; s.arm_agg_weight=k; s.chunks,s.time=deque(chunks),t; s.amean,s.astd=np.zeros(18),np.ones(18)
    _denormalize=staticmethod(np.asarray)
    def _query(s,rgb,state,t): return s.now,50
if __name__=='__main__':
    PL=Planner(CK,'cuda:0'); at24=at[at.src=='1224']; RU=runs(); rows=[]
    for r in sorted(at24.run.unique()):
        z=np.load(Z/f'{r}.npz'); C=z['C'].astype(float); T=len(C); d=pd.read_csv(R/'output/online'/r/'inference.csv',usecols=c+['step']); S=d[c].to_numpy(); g=at24[(at24.run==r)&(at24.n==1)].set_index('side'); cR=int(g.close.R); cL=int(g.close.L) if 'L' in g.index else None; im=lambda t: cv2.cvtColor(cv2.imread(str(R/'output/online'/r/'inputs'/f'{int(d.step[t]):06d}.png')),cv2.COLOR_BGR2RGB); cut=[0]+[int(x) for x in z['cuts'][1:-1]]
        sc=[('start',max(x for x in cut if x<=cR),cR)]
        if r in RU and len(RU[r]['closes'])>1: sc.append(('miss',cR,min(RU[r]['closes'][1][0],cR+150)))
        elif g.label.R=='grasp': sc.append(('grasp',cR,min(cR+50,T-1)))
        for name,a,b in sc:
            seg=max(x for x in cut if x<=a); Q=[]
            for k in KS:
                P=Pol(k,[],0)       # warm the internal state with the recorded plans of the segment
                for t in range(seg,a): P.now=C[t]; P._ensemble_step(None,S[t],t)
                Q.append(P)
            X=np.tile(S[a,A],(len(KS),1)); V_=np.tile(S[a,A]-S[max(a-1,0),A],(len(KS),1)); last=[None]*len(KS)
            for t in range(a,b+1):
                xr,xl=pos(X[:,7:]),pos(X[:,:7],'L'); rr,rl=pos(S[t,RA]),pos(S[t,:7],'L')
                H=PL([np.r_[X[i,:7],S[t,7:9],X[i,7:],S[t,16:]].astype(np.float32) for i in range(len(KS))],[im(t)]*len(KS))[...,:18].astype(float)
                for i,k in enumerate(KS):
                    Q[i].now=H[i]; st=S[t].copy(); st[A]=X[i]; u=Q[i]._ensemble_step(None,st,t)[1][A]; j=0. if last[i] is None else np.rad2deg(np.abs(u-last[i]).max()); last[i]=u
                    rows.append(dict(run=r,scene=name,K=-1 if k is None else k,t=t-a,first=t==a,end=t==b,cl=t==cL,rx=xr[i][0],ry=xr[i][1],rz=xr[i][2],lx=xl[i][0],rec_rx=rr[0],rec_lx=rl[0],jump=j,open=S[t,16]>.035)); n=p[:,0]*(u-X[i])+p[:,1]*V_[i]+p[:,2]; X[i]=X[i]+n; V_[i]=n
    D=pd.DataFrame(rows); D.to_csv(ME/'out/sim.csv',index=False,float_format='%.5g')
