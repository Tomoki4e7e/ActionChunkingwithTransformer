"""Probing, not proof: ④'s newest plan of the right hand at 30 / 15 / 5 steps before the first right close, 12.5 cm. One input of a day run is replaced by that of an evening run at the same lead time, and the reverse (every pair 10 x 8).
Outcome: hand position where the plan itself closes (first width < 25 mm, else its last step), mm. 'share' = part of the day->evening difference that the swap carries. Colour only = per-channel floor gain. -> swap.txt"""
import sys; from pathlib import Path
H=Path(__file__).resolve().parent; sys.path[:0]=[str(H.parent/'ensemble_cause')]
from common import *; H=Path(__file__).resolve().parent; sys.path[:0]=[str(R/'src')]
import cv2; cv2.setNumThreads(2); from regrasp_reach_eval import Planner; from replay import CK
PL=Planner(CK,'cuda:0'); c=[f'observed_{i}' for i in range(216)]; f=pd.read_csv(H/'feats.csv'); f=f[(f.pos==12.5)&(f.src!='demo')]
G={'picture':'im','colour only':'col','right arm':list(range(9,16)),'left arm':list(range(0,7)),'torques':list(range(18,36)),'touch':list(range(36,216)),'all numbers':list(range(216)),'everything':'all'}; D={}
for r in f.itertuples():
    p=R/f'output/online/eval_m4r2bin_{r.run}'; S=pd.read_csv(p/'inference.csv',usecols=c)[c].to_numpy(np.float32); D[r.run]=(S,p,int(r.close),np.array([r.floor_r,r.floor_g,r.floor_b]))
def get(r,L): S,p,k,fl=D[r]; t=max(k-L,0); return S[t],cv2.cvtColor(cv2.imread(str(p/f'inputs/{t:06d}.png')),cv2.COLOR_BGR2RGB)
def plans(st,im):
    C=np.concatenate([PL(st[a:a+64],im[a:a+64])[...,:18] for a in range(0,len(st),64)]); o=[]
    for ch in C: j=np.flatnonzero(ch[:,16]<.025); j=j[0] if len(j) else 49; o.append(np.r_[pos(ch[j,RA]),j])
    return np.array(o)
day,eve=f[f.src=='day'].run.tolist(),f[f.src=='eve'].run.tolist(); out=[]
for L in(30,15,5):
    X={r:get(r,L) for r in day+eve}; b=dict(zip(X,plans([X[r][0] for r in X],[X[r][1] for r in X]))); bd,be=np.array([b[r] for r in day]),np.array([b[r] for r in eve]); hd,he=[np.array([pos(X[r][0][RA]) for r in q]) for q in(day,eve)]
    out.append(f'{L} steps before: plan close x,y,z,step day {bd.mean(0).round(1)} (sd {bd.std(0,ddof=1).round(1)}) evening {be.mean(0).round(1)} (sd {be.std(0,ddof=1).round(1)}) | hand now day {hd.mean(0).round(1)} evening {he.mean(0).round(1)}'); full=be.mean(0)-bd.mean(0)
    for n,g in G.items():
        res=[]
        for A,B,sg in((day,eve,1),(eve,day,-1)):
            st,im,ba=[],[],[]
            for a in A:
                for q in B:
                    s,i=X[a][0].copy(),X[a][1]
                    if g in('im','all'): i=X[q][1]
                    if g=='col': i=np.clip(i*(D[q][3]/D[a][3]),0,255).astype(np.uint8)
                    if g=='all': s=X[q][0].copy()
                    if isinstance(g,list): s[g]=X[q][0][g]
                    st.append(s); im.append(i); ba.append(b[a])
            res.append(sg*(plans(st,im)-np.array(ba)).mean(0))
        res=np.array(res); m=res.mean(0); out.append(f'   {n:12s} change towards evening x {m[0]:+.1f} y {m[1]:+.1f} z {m[2]:+.1f} step {m[3]:+.1f}   (day base {res[0][:3].round(1)}, evening base {res[1][:3].round(1)})')
t='\n'.join(out); print(t); (H/'swap.txt').write_text(t+'\n')
