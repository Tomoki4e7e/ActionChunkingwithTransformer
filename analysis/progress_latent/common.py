import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='4'
import sys; from pathlib import Path
import numpy as np,pandas as pd,torch
torch.set_num_threads(4); ME=Path(__file__).resolve().parent; A=ME.parent; R=A.parent; os.chdir(R); sys.path[:0]=[str(R/'src'),str(A/'miss_cause'),str(A/'real_1224/ensemble_cause')]
from common_fk import pos
from residual_tactile import load_demos; from tactile_empty_pattern import EmptyPattern; from reach_set_eval import contact_label
DS='dataset/prepro_data/sock_regrasping_dataset_v4_rgb'; CK=R/'log/sock_v4/off_nogeom_noattn/20261222_0027_24'; EP=EmptyPattern(CK/'tactile_empty_pattern.npz'); st=np.load(CK/'dataset_stats.npz'); mu,sd=st['qpos_mean'],st['qpos_std']; PAT=np.load(R/'log/tactile_empty_pattern/both.npz')
TC={'L':slice(126,216),'R':slice(36,126)}; WD={'L':7,'R':16}; ARM={'L':slice(0,7),'R':slice(9,16)}; DEV='cuda:0'
G=dict(width=[7,8,16,17],arm=[*range(0,7),*range(9,16)],armtq=[*range(18,25),*range(27,34)],griptq=[25,26,34,35],touch=[*range(36,216)])
def prep(S): x=(EP.apply(np.asarray(S,float))-mu)/sd; x[:,36:]-=x[:20,36:].mean(0); return x.astype(np.float32)
def closes(S,h):
    w=S[:,WD[h]]; o=[]; k=0
    while True:
        c=np.flatnonzero((w[k+1:]<.025)&(w[k:-1]>=.025))
        if not len(c): return o
        c=k+1+int(c[0]); e=np.flatnonzero(w[c:]>.035); e=c+int(e[0]) if len(e) else len(w); C=S[:,TC[h]]-S[:5,TC[h]].mean(0)
        lab=contact_label(C[c+8:min(c+23,len(S))].mean(0),PAT[f"{'left' if h=='L' else 'right'}_u"]) if c+8<len(S) else 'none'
        if e-c>=15: o.append((c,e,lab))
        k=e
        if k>=len(w)-1: return o
def demos(s): return [(n.split('/')[-1],S) for n,S in load_demos(DS,s)]
def clean(S): q={h:closes(S,h) for h in 'LR'}; return all(len(q[h])==1 and q[h][0][2] not in('empty','none') for h in 'LR'),q
def mlp(a,b,hid=128,drop=0.): N=torch.nn; return N.Sequential(N.Linear(a,hid),N.ReLU(),N.Dropout(drop),N.Linear(hid,hid),N.ReLU(),N.Dropout(drop),N.Linear(hid,b))
def fit(net,X,Y,steps=3000,seed=0,noise=.1,loss='l2',wd=1e-3):
    torch.manual_seed(seed); net=net().to(DEV); X,Y=(torch.as_tensor(np.asarray(v,np.float32),device=DEV) for v in (X,Y)); o=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=wd)
    for i in range(steps):
        j=torch.randint(len(X),(1024,),device=DEV); d=net(X[j]+noise*torch.randn_like(X[j]))-Y[j]; l=(d**2).mean() if loss=='l2' else torch.nn.functional.smooth_l1_loss(d,0*d); o.zero_grad(); l.backward(); o.step()
        if i==int(.75*steps): o.param_groups[0]['lr']=2e-4
    return net.eval()
def run(nets,X):
    with torch.no_grad(): return torch.stack([n(torch.as_tensor(np.asarray(X,np.float32),device=DEV)) for n in nets]).mean(0).cpu().numpy()
def auc(p,n):
    p,n=np.asarray(p,float),np.asarray(n,float); p,n=p[np.isfinite(p)],n[np.isfinite(n)]; return (p[:,None]>n).mean() if len(p) and len(n) else np.nan
