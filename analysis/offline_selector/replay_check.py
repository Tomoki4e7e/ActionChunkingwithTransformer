"""live.Bank step by step must give the same choices as the stored scores (same run, recorded states)"""
from live import *
import torch
M=Models(); ix=np.load(OUT/'scores/index.npz'); st=np.r_[0,np.cumsum(ix['n'])]; B=np.load(OUT/'scores/BEH.npz')
for name in ('eval_m4bin_normal_10cm_02','eval_m13r2bin_normal_10cm_03'):
    i=list(ix['names']).index(name); z=np.load(CACHE/f'real__{name}.npz'); S,F,P=z['S'],z['F'],z['P']; f=int(ix['judge'][i]); rules=[r for r in testset() if '|' not in r or (OUT/f"models/{r.split('|')[0]}.pt").is_file()]; b=Bank(M,rules,[f]*len(rules),np.repeat(S[:5].mean(0)[None],len(rules),0),[S[:1]]*len(rules)); b.t[:]=0
    for t in range(250): b.step(np.arange(len(rules)),np.repeat(S[t][None],len(rules),0),np.repeat(F[t][None],len(rules),0),np.repeat(P[t][None],len(rules),0))
    a=slice(st[i],st[i]+250); cok=np.ones((250,6),bool); cok[:1,2]=0; cok[:5,3]=0; cok[:15,4]=0; cok[:30,5]=0; sup=(B['dist'][a]<=1)&(B['pg'][a]>=.01)
    for r,p in zip(rules,b.pick):
        if '|' in r: c,s,m=r.split('|'); q=np.load(OUT/f'scores/{c}.npz')['q'][int(s),a]; ok=cok&sup if m=='1' else cok; ref=np.where(ok.any(1),np.where(ok,q,-1e9).argmax(1),0); print(name,r,'same choice',(ref==np.array(p)).mean().round(3))
