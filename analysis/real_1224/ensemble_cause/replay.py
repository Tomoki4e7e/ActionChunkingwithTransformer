"""Rebuild every plan and the exact ensemble weights of the RIGHT arm in the 12-24 runs of ④ (k=.01, gripper-agg 1.0, fade 10), from the recorded inputs. Read-only on logs.
Check: rebuilt command against the logged one. -> out/<run>.npz: C (T,50,18 float32 plans), W (T,50; weight of the plan of age a), S (T,18), cmd (T,18), seg start index, reb (T,7), t (image time)"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import sys; from pathlib import Path
R=Path(__file__).resolve().parents[3]; ME=Path(__file__).resolve().parent; sys.path[:0]=[str(R/'src')]
import numpy as np,pandas as pd,cv2; cv2.setNumThreads(2)
from regrasp_reach_eval import Planner
CK=str(R/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt'); LW,RW=7,16; A=slice(9,16)
def weights(C,w16,k=.01,gk=1.,keep=3,fade=10,below=.025,above=.035):
    """ages x time weights of the right arm; the logic of ChunkPolicy._ensemble_step/_reopening_grippers for finger 16, one uninterrupted segment"""
    T=len(C); W=np.zeros((T,50)); closed=None; frm=None; ev=[]
    for t in range(T):
        q=np.arange(max(0,t-49),t+1); w=np.exp(-k*np.arange(len(q))); w/=w.sum(); arm=w
        if w16[t]>=below: closed=None
        else:
            closed=t if closed is None else closed; rec=q>=closed+keep
            if rec.sum()>=keep:
                n=np.exp(-gk*(len(q)-1-np.arange(len(q))))[rec]; p=n@C[q[rec],t-q[rec],RW]/n.sum()
                if p>above:
                    st,dr,go=frm or (-1,-1,-1); g=st if t-dr>=fade else go; frm=(t-keep+1,t,g); ev.append(t)
        if frm and not (q>=frm[0]).all():
            st,dr,go=frm; f=max(0.,1-(t-dr)/fade); arm=w*np.where(q>=st,1.,f*(q>=go)); arm=arm/arm.sum()
        W[t,t-q]=arm
    return W,ev
if __name__=='__main__':
    pl=Planner(CK,'cuda:0'); c=[f'observed_{i}' for i in range(216)]; J=[f'right_arm/joint_{i}' for i in range(1,8)]; at=pd.read_csv(R/'analysis/real_1224/regrasp/attempts.csv'); at=at[(at.src=='1224')&(at.side=='R')]
    runs=sys.argv[1:] or sorted(at[at.n==1].run)
    for r in runs:
        p=R/'output/online'/r; d=pd.read_csv(p/'inference.csv',usecols=c+J+['image_monotonic_s','step','published']); S=d[c].to_numpy(); out=[]
        for a in range(0,len(S),64):
            im=[cv2.cvtColor(cv2.imread(str(p/'inputs'/f'{int(s):06d}.png')),cv2.COLOR_BGR2RGB) for s in d.step[a:a+64]]; out.append(pl(list(S[a:a+64].astype(np.float32)),im)[...,:18].astype(np.float32))
        C=np.concatenate(out); tm=d.image_monotonic_s.to_numpy(); cuts=[0]+[i+1 for i in np.flatnonzero(np.diff(tm)>1.)]+[len(S)]; W=np.zeros((len(S),50)); ev=[]
        for a,b in zip(cuts[:-1],cuts[1:]): W[a:b],e=weights(C[a:b],S[a:b,RW]); ev+=[a+x for x in e]
        reb=np.zeros((len(S),7))
        for t in range(len(S)):
            g=np.flatnonzero(W[t]); reb[t]=W[t,g]@C[t-g,g,A]
        cmd=d[J].to_numpy(); e=np.rad2deg(np.abs(reb-cmd)); np.savez_compressed(ME/f'out/{r}.npz',C=C,W=W.astype(np.float32),S=S[:,:18],cmd=cmd,reb=reb,cuts=cuts,ev=ev,t=tm)
        print(r[-9:],len(S),'cuts',cuts[1:-1],'rebuild error deg median %.4f p99 %.4f max %.3f'%(np.median(e),np.percentile(e,99),e.max()),flush=True)
