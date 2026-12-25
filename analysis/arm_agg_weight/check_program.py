"""Today's 50 recorded runs through the program code: ArmAggPolicy without the option must equal ChunkPolicy bit for bit and the logged commands; with K only the 14 arm joints may differ; same decisions of the gripper rule. -> out/check_program.txt"""
from sim import *; import rt_control_ACT_xela as live; import json
J=[*live.JOINT_NAMES]; o=[]; mx=0; same=True; grip=True; ev=True; jump={}
class Old(live.ChunkPolicy):
    __init__=Pol.__init__; _denormalize=staticmethod(np.asarray); _query=Pol._query
n=0
for f in sorted(Z.glob('*.npz')):
    z=np.load(f); C=z['C'].astype(float); W=pd.read_csv(R/'output/online'/f.stem/'inference.csv',usecols=J+['observed_7','observed_16']+[f'predicted_{i}' for i in range(18)]); w=W[['observed_7','observed_16']].to_numpy(); pr=W[[f'predicted_{i}' for i in range(18)]].to_numpy(); P={}
    for t in range(len(C)):
        if t in z['cuts'][:-1]: P={'old':Old(None,[],0),None:Pol(None,[],0),.05:Pol(.05,[],0),.1:Pol(.1,[],0),.03:Pol(.03,[],0),0.:Pol(0.,[],0)}; prev={}
        st=np.zeros(216); st[[7,16]]=w[t]; u={}
        for k,q in P.items(): q.now=C[t]; u[k]=q._ensemble_step(None,st,t)[1]
        same&=np.array_equal(u['old'],u[None]); G=[7,8,16,17]; grip&=all(np.array_equal(u['old'][G],u[k][G]) for k in P); ev&=all(P[k].gripper_from==P['old'].gripper_from for k in P); mx=max(mx,np.abs(u['old']-pr[t]).max()); n+=1
        for k in u:
            if k in prev: jump.setdefault(k,[]).append(np.rad2deg(np.abs(u[k][A]-prev[k][A]).max()))
        prev=u
t=f'{n} steps, 50 runs. Without the option identical to rt_control_ACT_xela.py: {same}. Largest difference to the logged model output (rad / m): {mx:.2g}. With K: grippers identical {grip}, gripper-rule state identical {ev}.\ncommand change per step on the recorded plans, deg, 99 % / 99.9 % / max: '+'; '.join(f'{"today" if k=="old" else k}: {np.percentile(v,99):.2f} / {np.percentile(v,99.9):.2f} / {max(v):.2f}' for k,v in jump.items() if k is not None); print(t); (ME/'out/check_program.txt').write_text(t+'\n')
