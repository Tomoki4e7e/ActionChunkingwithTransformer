"""sequences for the trust models: seq(tag,h) / pseudo(file) -> dict of arrays"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='4'
import sys; from pathlib import Path; import numpy as np,pandas as pd,torch
torch.set_num_threads(4); ME=Path(__file__).resolve().parent; MS=ME.parent/'mixed_state'; PT=ME.parent/'plan_touch_gap'; R=ME.parents[1]; sys.path.insert(0,str(R/'src')); DEV='cuda:0'
_s=(MS/'model.py').read_text(); sys_path=str(MS/'model.py'); ns={'__file__':sys_path,'__name__':'m'}
exec(_s[:_s.index("def fit(")].replace("(ME/'sig').mkdir(exist_ok=True)","pass"),ns); Net,prep,T_,W=ns['Net'],ns['prep'],ns['T_'],ns['W']
nets=[]
for sd_ in torch.load(MS/'nets.pt',map_location=DEV,weights_only=True): n=Net().to(DEV); n.load_state_dict(sd_); nets.append(n.eval())
H={'L':list(range(0,8)),'R':list(range(9,17))}; A=np.arange(50); rms=lambda y:np.sqrt((y**2).mean(-1)); st=np.load(ns['CK']/'dataset_stats.npz'); am,sd=st['action_mean'],st['action_std']
def feats(S):
    x=prep(S); X=torch.as_tensor(x,device=DEV); o={}
    with torch.no_grad(): Y=[torch.stack([n(X,torch.tensor([v],device=DEV).float().expand(len(X),3)) for n in nets]).mean(0).cpu().numpy() for v in ((1,0,0),(1,1,0),(0,1,0))]
    for h,t in T_.items(): m=rms(x[:,t]); e=[rms(y[:,t]) for y in Y]; o[h]=np.stack([e[0]-m,e[1]-m,e[2]-m,m,e[0]],1).astype(np.float32)
    return o
def byage(P,ok): q=np.arange(len(ok))[:,None]-A; return P[np.maximum(q,0),A]
def obs(Zq,T,j=5):   # contact size planned by the plan of age a for t+1..t+j ; nan where outside
    q=np.arange(T)[:,None]-A; o=np.full((T,50,j),np.nan,np.float32)
    for i in range(1,j+1): s=A+i; g=s<50; o[:,g,i-1]=Zq[np.maximum(q[:,g],0),s[g]]
    return o
def ahead(z,j=5): T=len(z); return np.stack([np.where(np.arange(T)+i<T,z[np.minimum(np.arange(T)+i,T-1)],np.nan) for i in range(1,j+1)],1).astype(np.float32)
C18={}; F_={}
def load(tag):
    if tag not in C18: d=np.load(MS/'c18'/f'{tag}.npz'); C18[tag]=dict(C=d['C'].astype(np.float32),ok=d['ok'],S=d['S'],z=dict(np.load(ME/'z'/f'{tag}.npz')))
    return C18[tag]
def pack(C,ok,F,Zq,zx,S,h,**k):
    T=len(C); e=byage(Zq,ok)-zx[:,None]; return dict(C=C,ok=ok,F=F,E=np.where(ok,e,0).astype(np.float32),Zf=obs(Zq,T),zf=ahead(zx),y=((S[:,H[h]]-am[H[h]])/sd[H[h]]).astype(np.float32),S=S,h=h,**k)
def full_state(tag):
    from residual_tactile import load_demos
    global _D
    if '_D' not in globals(): _D={'demo_c__'+n.split('/')[1]:S for s in ('test','eval') for n,S in load_demos(str(R/ns['DS']),s)}
    return _D[tag]
def real_state(run):
    f=ME/f'rs/{run}.npy'
    return np.load(f) if f.is_file() else pd.read_csv(R/'output/online'/run/'inference.csv',usecols=[f'observed_{i}' for i in range(216)]).to_numpy()
def seq(tag,h):
    d=load(tag)
    if tag not in F_: F_[tag]=feats(full_state(tag) if tag.startswith('demo') else real_state(tag.split('__')[1]))
    return pack(d['C'][...,H[h]],d['ok'],F_[tag][h],d['z'][f'Zq_{h}'],d['z'][f'zx_{h}'],d['S'][:,:18],h,tag=tag)
def old(run,h,a):
    tag=f'old__{run}__{h}'; d=load(tag); f=F_.setdefault('o'+run,None) or feats(real_state(run)); F_['o'+run]=f; return pack(d['C'][...,H[h]],d['ok'],f[h][a:a+len(d['C'])],d['z'][f'Zq_{h}'],d['z'][f'zx_{h}'],d['S'][:,:18],h,tag=tag)
def pseudo(f):
    d=np.load(f); tag=f.stem.rsplit('__',2)[0]; h=str(d['h']); c=int(d['close']); b=load(tag); S=d['S']; T=len(S); a=max(0,c-60); Pq=np.zeros((T,50,18),np.float32)
    for s in range(50): n=min(c,len(b['C'])-s); Pq[:n,s]=b['C'][s:s+n,s]
    Pq[c:]=d['P']; Zq=np.concatenate([b['z'][f'Zq_{h}'][:c],d[f'Zq_{h}']]); zx=np.concatenate([b['z'][f'zx_{h}'][:c],d[f'zx_{h}']]); q=np.arange(T)[:,None]-A; ok=q>=0; C=byage(Pq,ok)
    o=pack(C[...,H[h]],ok,feats(S)[h],Zq,zx,S[:,:18],h,tag=tag); r={k:(v[a:] if isinstance(v,np.ndarray) else v) for k,v in o.items()}; r['c']=c-a; r['kind']=f.stem.rsplit('__',1)[1]; r['name']=f.stem; r['ok']=r['ok']&(q[a:]>=a); return r
