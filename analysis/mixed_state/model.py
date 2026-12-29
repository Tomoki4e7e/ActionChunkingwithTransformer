"""mixed joint/torque/touch representation from success demos only -> sig/<tag>.npz (per step, hand) for real runs of ④, old runs and 40 unseen demos"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='4'
import sys; from pathlib import Path
import numpy as np,pandas as pd,torch
torch.set_num_threads(4); ME=Path(__file__).resolve().parent; R=ME.parents[1]; os.chdir(R); sys.path.insert(0,str(R/'src')); (ME/'sig').mkdir(exist_ok=True)
from residual_tactile import load_demos; from tactile_empty_pattern import EmptyPattern; from reach_set_eval import contact_label
DS='dataset/prepro_data/sock_regrasping_dataset_v4_rgb'; CK=R/'log/sock_v4/off_nogeom_noattn/20261222_0027_24'; EP=EmptyPattern(CK/'tactile_empty_pattern.npz'); st=np.load(CK/'dataset_stats.npz'); mu,sd=st['qpos_mean'],st['qpos_std']; PAT=np.load(R/'log/tactile_empty_pattern/both.npz')
MOD=dict(joint=slice(0,18),torque=slice(18,36),touch=slice(36,216)); T_={'L':slice(126,216),'R':slice(36,126)}; W={'L':7,'R':16}; DEV='cuda:0'
def prep(S): x=(EP.apply(np.asarray(S,float))-mu)/sd; x[:,36:]-=x[:20,36:].mean(0); return x.astype(np.float32)
def empty(S):      # any empty close in the demo
    for h,(t,w,k) in {'L':(T_['L'],7,'left'),'R':(T_['R'],16,'right')}.items():
        C=S[:,t]-S[:5,t].mean(0); on=np.flatnonzero((S[1:,w]<.025)&(S[:-1,w]>=.025))+1
        for c in on:
            if c+15<len(S) and (S[c:c+15,w]<.035).all() and contact_label(C[c+8:min(c+23,len(S))].mean(0),PAT[f'{k}_u']) in ('empty','none'): return True
    return False
class Net(torch.nn.Module):
    def __init__(s):
        super().__init__(); N=torch.nn; f=lambda a,b:N.Sequential(N.Linear(a,128),N.ReLU(),N.Linear(128,b)); s.e=N.ModuleDict({m:f(q.stop-q.start,64) for m,q in MOD.items()}); s.d=N.ModuleDict({m:f(64,q.stop-q.start) for m,q in MOD.items()})
    def forward(s,x,on):   # on: (B,3) which modalities are seen
        z=sum(s.e[m](x[:,q])*on[:,i:i+1] for i,(m,q) in enumerate(MOD.items()))/on.sum(1,keepdim=True); return torch.cat([s.d[m](z) for m in MOD],1)
def fit(X,seed):
    torch.manual_seed(seed); n=Net().to(DEV); o=torch.optim.AdamW(n.parameters(),1e-3,weight_decay=1e-3); X=torch.as_tensor(X,device=DEV)
    for i in range(6000):
        x=X[torch.randint(len(X),(1024,),device=DEV)]; on=(torch.rand(len(x),3,device=DEV)<.6).float(); on[on.sum(1)==0]=1; y=n(x+.1*torch.randn_like(x),on); l=sum((y[:,q]-x[:,q]).pow(2).mean() for q in MOD.values()); o.zero_grad(); l.backward(); o.step()
        if i==4500: o.param_groups[0]['lr']=2e-4
    return n.eval()
tr=load_demos(DS,'train'); keep=[S for _,S in tr if not empty(S)]; print(len(tr),'train demos,',len(keep),'without an empty close'); X=np.concatenate([prep(S) for S in keep]); nets=[fit(X,s) for s in range(3)]
torch.save([n.state_dict() for n in nets],ME/'nets.pt')
SEE={'M':(1,1,0),'J':(1,0,0),'T':(0,1,0),'all':(1,1,1),'touch':(0,0,1)}
def signals(S):
    x=prep(S); X=torch.as_tensor(x,device=DEV); o={}; r=lambda y:np.sqrt((y**2).mean(-1))
    with torch.no_grad(): Y={k:torch.stack([n(X,torch.tensor([v],device=DEV).float().expand(len(X),3)) for n in nets]).mean(0).cpu().numpy() for k,v in SEE.items()}
    for h in 'LR':
        t=T_[h]; a=slice(0,9) if h=='L' else slice(9,18); q=slice(18,27) if h=='L' else slice(27,36)
        for k in 'MJT': o[f'{k}+_{h}']=r(Y[k][:,t])-r(x[:,t])
        o[f'Mrec_{h}']=(r(Y['all'][:,t]-x[:,t])+r(Y['all'][:,a]-x[:,a])+r(Y['all'][:,q]-x[:,q]))/3; o[f'Trec_{h}']=r(Y['touch'][:,t]-x[:,t])
    return o
if __name__!='__main__': raise SystemExit
for s in ('test','eval'):
    for n,S in load_demos(DS,s): np.savez(ME/f"sig/demo_c__{n.split('/')[1]}.npz",**signals(S))
c=[f'observed_{i}' for i in range(216)]; O=R/'output/online'; old=pd.read_csv(ME.parent/'plan_touch_gap/out/confirm.csv').run.unique()
for p in sorted(O.glob('eval_m4*')): np.savez(ME/f'sig/real__{p.name}.npz',**signals(pd.read_csv(p/'inference.csv',usecols=c).to_numpy()))
for r in old: np.savez(ME/f'sig/old__{r}.npz',**signals(pd.read_csv(O/r/'inference.csv',usecols=c).to_numpy()))
