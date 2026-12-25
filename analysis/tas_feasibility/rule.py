import sys; from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from collections import deque
from tactile_empty_pattern import EmptyPattern
H_=Path(__file__).resolve().parent; PAT=EmptyPattern(H_.parents[1]/'log/tactile_empty_pattern/both.npz'); AGES=np.arange(0,30,2)
class Sel(nn.Module):
    def __init__(s):
        super().__init__(); f=lambda i:nn.Sequential(nn.Linear(i,256),nn.ReLU(),nn.Dropout(.1),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,64)); s.q,s.k,s.tau=f(216+15*18),f(18),.1
    def forward(s,x,c): return (F.normalize(s.q(torch.cat([x,c.flatten(1)],1)),dim=-1)[:,None]*F.normalize(s.k(c),dim=-1)).sum(-1)/s.tau
class Tas:
    """Rule object (chunk, state) -> command; baseline of torque / touch = mean of the first 5 states it is given (hands open)."""
    M={}
    def __init__(s,seed,base=None):
        if seed not in s.M:
            z=torch.load(H_/f'out/sel{seed}.pt',weights_only=False); n=Sel(); n.load_state_dict(z['net']); s.M[seed]=(n.eval(),z)
        s.n,s.z=s.M[seed]; s.h=deque(maxlen=30); s.first=[]; s.base=base; s.age=[]
    def __call__(s,chunk,state):
        s.h.append(np.asarray(chunk,float)); X=PAT.apply(np.asarray(state,np.float64)[None])[0]
        if s.base is None or len(s.first)<5 and s.first: s.first.append(X[18:]); s.base=np.mean(s.first,0)
        av=[a for a in AGES if a<len(s.h)]; c=np.stack([s.h[-1-min(a,len(s.h)-1)][min(a,len(s.h)-1)] for a in AGES]); x=np.r_[X[:18],X[18:36]-s.base[:18],(X[36:]-s.base[18:])/1000]; z=s.z
        with torch.no_grad(): sc=s.n(torch.as_tensor(np.clip((x-z['mu'])/z['sd'],-8,8),dtype=torch.float32)[None],torch.as_tensor((c-z['cm'])/z['cs'],dtype=torch.float32)[None])[0].numpy()
        i=int(sc[:len(av)].argmax()); s.age.append(int(AGES[i])); return c[i]
