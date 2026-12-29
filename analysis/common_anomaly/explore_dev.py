"""why did the single threshold fail? existing P (EP) channels, runs BEFORE 12-24 only; where do the demo maxima come from"""
from pathlib import Path; import numpy as np,pandas as pd; OWN=Path(__file__).resolve().parent
X={f.stem:dict(np.load(f)) for f in (OWN/'cache/score_p_ep').glob('*.npz') if 'm4r2_trial' not in f.stem}; D=[k for k in X if k.startswith('demo')]
def hold(S):
    c=(S<.025).all(1); i=np.flatnonzero(c); 
    if not len(i): return 0,len(S)
    s=i[0]; e=np.flatnonzero(~c[s:]); return s,s+(e[0] if len(e) else len(S)-s)
C=[f'{a}_{c}' for a in 'XT' for c in ('picture','joints_L','joints_R','torque_L','torque_R','touch_L','touch_R')]
for c in C:
    m=[];w=[]
    for d in D: s,e=hold(X[d]['S']); v=X[d][c]; m.append(v[:e].max()); w.append((v.argmax()>=e))
    print(f'{c:12s} demo max whole {np.quantile([X[d][c].max() for d in D],.9):.2f}, up to release {np.quantile(m,.9):.2f}; max after the release in {np.mean(w):.0%}')
print([ (len(X[d]["S"]),)+hold(X[d]["S"]) for d in D][:30])
