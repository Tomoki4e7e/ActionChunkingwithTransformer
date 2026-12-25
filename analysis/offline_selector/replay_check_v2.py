"""live_v2 step by step = stored open-loop choices"""
from live_v2 import *
M=Models(); ix=np.load(OUT/'scores/index.npz'); st=np.r_[0,np.cumsum(ix['n'])]; z_=np.load(OUT2/'choices.npz'); rl=list(z_['rules']); CH=z_['ch']; use=[r for r in rl if 'RND' not in r]
for name in ('eval_m4bin_normal_10cm_02','eval_m13r2bin_normal_10cm_03'):
    i=list(ix['names']).index(name); z=np.load(CACHE/f'real__{name}.npz'); S,F,P=z['S'],z['F'],z['P']; f=int(ix['judge'][i]); n=len(use); T=min(300,len(S)); b=Bank(M,use,[f]*n,np.repeat(S[:5].mean(0)[None],n,0),[S[:1]]*n)
    for t in range(T): b.step(np.arange(n),*[np.repeat(x[t][None],n,0) for x in (S,F,P)])
    a=[(CH[rl.index(r),st[i]:st[i]+T]==np.array(p)).mean() for r,p in zip(use,b.pick)]; print(name,'same choice, min / mean over',n,'rules',round(min(a),3),round(float(np.mean(a)),4),'worst',use[int(np.argmin(a))])
