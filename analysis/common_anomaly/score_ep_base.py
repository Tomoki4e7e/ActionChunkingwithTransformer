"""features (success demos only) and the scores A, A1, B, C, D of the README for unseen demos and robot runs -> cache/score/<name>.npz"""
import os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='4'
from pathlib import Path; OWN=Path(__file__).resolve().parent; R=OWN.parents[1]; os.chdir(R); sys.path[:0]=[str(R/'src')]
import numpy as np,pandas as pd,torch; torch.set_num_threads(4); DEV='cuda:0'; torch.manual_seed(0); np.random.seed(0)
from residual_tactile import load_demos; from reach_set_eval import contact_label
DS='dataset/prepro_data/sock_regrasping_dataset_v4_rgb'; PAT=dict(np.load(R/'log/tactile_empty_pattern/both.npz')); (OWN/'cache/score').mkdir(exist_ok=True)
from tactile_empty_pattern import EmptyPattern
EPA=EmptyPattern(R/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/tactile_empty_pattern.npz')
def empty(S):      # used only to keep demos with a miss out of the training and threshold sets
    for t,w,k in ((slice(126,216),7,'left'),(slice(36,126),16,'right')):
        C=S[:,t]-S[:5,t].mean(0); on=np.flatnonzero((S[1:,w]<.025)&(S[:-1,w]>=.025))+1
        if any(c+15<len(S) and (S[c:c+15,w]<.035).all() and contact_label(C[c+8:min(c+23,len(S))].mean(0),PAT[f'{k}_u']) in ('empty','none') for c in on): return True
    return False
img=lambda n:np.load(OWN/f'cache/img/{n}.npy').astype(np.float32)
sets={s:[(n.split('/')[1],np.asarray(S,np.float32)) for n,S in load_demos(DS,s)] for s in ('train','test','eval')}; tr=[(n,S) for n,S in sets['train'] if not empty(S)]; Q=lambda S:EPA.apply(np.asarray(S,float)).astype(np.float32); emp={n for s_ in sets for n,S in sets[s_] if empty(S)}; sets={k:[(n,Q(S)) for n,S in v] for k,v in sets.items()}; tr=[(n,S) for n,S in sets['train'] if n not in emp]
# ---- features: joints (with widths), torque, touch per hand, picture; torque / touch / picture relative to the first 5 frames
cen=lambda x:x-x[:5].mean(0)
def pca(X,k): m=X.mean(0); u,s,v=torch.pca_lowrank(torch.as_tensor(X-m,device=DEV),k+8,niter=4); return m,v[:,:k].cpu().numpy()
XT=np.concatenate([cen(S[:,36:]) for _,S in tr]); st=XT.std(0)+1e-6; PT={h:pca(XT[:,q]/st[q],10) for h,q in (('R',slice(0,90)),('L',slice(90,180)))}
XI=np.concatenate([cen(img(n))[::2] for n,_ in tr]); PI=pca(XI,32)
def feats(n,S):
    t=cen(S[:,36:])/st; o=[]
    for h,q in (('R',slice(0,90)),('L',slice(90,180))): m,v=PT[h]; x=t[:,q]-m; z=x@v; o+=[z,np.linalg.norm(x-z@v.T,axis=1,keepdims=True)]
    return [((cen(img(n))-PI[0])@PI[1])[:len(S)],S[:,:18],cen(S[:,18:36]),np.concatenate(o,1)]
M=['picture','joints','torque','touch']; F={n:feats(n,S) for s in sets for n,S in sets[s]}; base={n:[a.mean(0) for a in F[n]] for n,_ in tr}
mu=[np.concatenate([F[n][m] for n,_ in tr]).mean(0) for m in range(4)]; sd=[np.concatenate([F[n][m] for n,_ in tr]).std(0)+1e-6 for m in range(4)]
sd[0][:]=np.sqrt((sd[0]**2).mean()); sd[3][:]=np.sqrt((sd[3]**2).mean())            # keep the PCA scale
nz=lambda f:[torch.as_tensor((f[m]-mu[m])/sd[m]/np.sqrt(f[m].shape[1]),device=DEV).float() for m in range(4)]
LAG=[0,10,30,60]; lag=lambda x,l:x[torch.clamp(torch.arange(len(x),device=DEV)-l,min=0)]
Ztr=[nz(F[n]) for n,_ in tr]; ID=torch.cat([torch.full((len(z[0]),),i,device=DEV) for i,z in enumerate(Ztr)]); B0=[torch.cat([z[m] for z in Ztr]) for m in range(4)]; BL=[[torch.cat([lag(z[m],l) for z in Ztr]) for m in range(4)] for l in LAG]
def d2(z,B,own): d=torch.cdist(z,B)**2; return d if own is None else d.masked_fill(ID[None]==own,1e9)
kth=lambda d,k=5:d.topk(k,1,largest=False).values.mean(1)
sc=torch.ones(4,device=DEV)
@torch.no_grad()
def dists(z,own):   # per lag and modality
    return [[d2(lag(z[m],l),BL[i][m],own)/sc[m] for m in range(4)] for i,l in enumerate(LAG)]
with torch.no_grad(): sc=torch.stack([torch.stack([kth(d2(Ztr[i][m],B0[m],i)).median() for i in range(0,len(tr),4)]).median() for m in range(4)])
# ---- D: network, history up to t-10 -> now
H=[10,20,40]; DIM=[b.shape[1] for b in B0]; NO=sum(DIM)
inp=lambda z:torch.cat([lag(z[m],l)*np.sqrt(DIM[m]) for l in H for m in range(4)],1); tgt=lambda z:torch.cat([z[m]*np.sqrt(DIM[m]) for m in range(4)],1)
XI_,XO_=torch.cat([inp(z) for z in Ztr]),torch.cat([tgt(z) for z in Ztr])
def fit(seed):
    torch.manual_seed(seed); N=torch.nn; g=torch.randperm(len(tr),device=DEV); va=torch.isin(ID,g[:15]); ti,vi=torch.where(~va)[0],torch.where(va)[0]; n=N.Sequential(N.Linear(XI_.shape[1],256),N.ReLU(),N.Dropout(.2),N.Linear(256,256),N.ReLU(),N.Dropout(.2),N.Linear(256,2*NO)).to(DEV); o=torch.optim.AdamW(n.parameters(),1e-3,weight_decay=1e-2); best=(1e9,None)
    def L(i): m,s=n(XI_[i]).chunk(2,1); s=s.clamp(-4,3); return (.5*((XO_[i]-m)/s.exp())**2+s).mean()
    for k in range(4000):
        n.train(); l=L(ti[torch.randint(len(ti),(1024,),device=DEV)]); o.zero_grad(); l.backward(); o.step()
        if k%200==199:
            n.eval(); 
            with torch.no_grad(): v=L(vi).item()
            if v<best[0]: best=(v,{a:b.clone() for a,b in n.state_dict().items()})
    n.load_state_dict(best[1]); print('net',seed,'validation nll',best[0],flush=True); return n.eval()
nets=[fit(s) for s in range(3)]; sp=np.cumsum([0]+DIM)
@torch.no_grad()
def score(z,own=None):
    o={}; D=dists(z,own); A=[D[0][m] for m in range(4)]; o['A']=kth(sum(A)); o['B']=kth(sum(D[i][m] for i in range(len(LAG)) for m in range(4)))
    near=(sum(D[i][m] for i in range(len(LAG)) for m in range(4))).argmin(1); C=[]
    for m in range(4):
        o['A1_'+M[m]]=kth(A[m]); o['B1_'+M[m]]=kth(sum(D[i][m] for i in range(len(LAG)))); rest=sum(A[k] for k in range(4) if k!=m); i=rest.topk(20,1,largest=False).indices; nb=B0[m][i]; c=nb.mean(1); C.append((z[m]-c).norm(dim=1)/(((nb-c[:,None])**2).sum(2).mean(1).sqrt()+.25*sc[m].sqrt())); o['C1_'+M[m]]=C[-1]
    o['C']=torch.stack(C).max(0).values; y=tgt(z); q=[n(inp(z)).chunk(2,1) for n in nets]; mean=torch.stack([a for a,_ in q]).mean(0); var=torch.stack([a**2+(2*b.clamp(-4,3)).exp() for a,b in q]).mean(0)-mean**2; r=(y-mean)**2/var
    for m in range(4): o['D1_'+M[m]]=r[:,sp[m]:sp[m+1]].mean(1).sqrt()
    o['D']=torch.stack([o['D1_'+k] for k in M]).mean(0); o={k:v.float().cpu().numpy() for k,v in o.items()}; o['near_demo']=ID[near].cpu().numpy(); return o
runs=pd.read_csv(OWN/'out/holds.csv').run
for s in ('test','eval'):
    for n,S in sets[s]: np.savez(OWN/f'cache/score/{"emp" if empty(S) else "demo"}__{n}.npz',S=S[:,[7,16]],**score(nz(F[n])))
for r in runs: S=np.load(OWN/f'cache/state_{r}.npy'); z=nz(feats(r,S)); np.savez(OWN/f'cache/score/real__{r}.npz',S=S[:,[7,16]],**score(z))
print('scales',sc.cpu().numpy(),'train',len(tr),{k:len(list((OWN/'cache/score').glob(k+'__*'))) for k in ('demo','emp','real')})
