"""A/H: 入力を1種類ずつ入れ替えたとき、最新の計画の「閉じる位置」が何mm動くか -> out/swap.csv
donor 'own' = 同じ試行の最初の接近の同じ段階; 'other' = 5cm以上違う靴下位置で、最初の閉じが把持できた試行の同じ段階（3本）"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path
ME=Path(__file__).resolve().parent; R=ME.parents[1]; sys.path[:0]=[str(R/'src'),str(R/'analysis/real_1224/ensemble_cause')]
from common import pos,RA; import numpy as np,pandas as pd,cv2,functools; cv2.setNumThreads(2)
from regrasp_reach_eval import Planner; from replay import CK
PL=Planner(CK,'cuda:0'); E=pd.read_csv(ME/'out/errors.csv'); rng=np.random.default_rng(0)
G={'画像':'im','右腕の関節':list(range(9,16)),'左腕の関節':list(range(0,7)),'指の開き':[7,8,16,17],'トルク':list(range(18,36)),'右の触覚':list(range(36,126)),'左の触覚':list(range(126,216)),'画像以外すべて':'st','すべて':'all'}
@functools.lru_cache(None)
def st(r): d=pd.read_csv(R/'output/online'/r/'inference.csv',usecols=[f'observed_{i}' for i in range(216)]+['step']); return d[[f'observed_{i}' for i in range(216)]].to_numpy(np.float32),d.step.to_numpy()
@functools.lru_cache(4000)
def im(r,t): return cv2.cvtColor(cv2.imread(str(R/'output/online'/r/'inputs'/f'{int(st(r)[1][t]):06d}.png')),cv2.COLOR_BGR2RGB)
f=E[E.n==1].set_index('run'); held=f[f.ok]; Q=[]; IN=[]; IM=[]
def add(key,s,i): Q.append(key); IN.append(s); IM.append(i)
def mix(a,ia,b,ib,g):
    if g=='im': return a,ib
    if g=='st': return b,ia
    if g=='all': return b,ib
    s=a.copy(); s[g]=b[g]; return s,ia
for r,g in E.groupby('run'):
    g=g.sort_values('n'); c1=int(g.close.iloc[0]); p=g.pos.iloc[0]; re=g[(g.n>1)&g.prevmiss]; re=re.iloc[np.unique(np.linspace(0,len(re)-1,min(len(re),6)).astype(int))] if len(re) else re
    for kind,cs in (('1回目',[(1,c1,0,bool(g.ok.iloc[0]))]),('閉じ直し',[(int(x.n),int(x.close),int(E[(E.run==r)&(E.n==x.n-1)].open.iloc[0]),bool(x.ok)) for x in re.itertuples()])):
        for n,c,o0,ok in cs:
            oth=rng.choice(held.index[(held.pos-p).abs()>=5],3,replace=False)
            for l in (6,10):
                t=c-l
                if t<=o0 or st(r)[0][t,16]<.035: continue
                a,ia=st(r)[0][t],im(r,t); k=(r,kind,n,ok,p,l,t); add(k+('元のまま','-',p),a,ia)
                for m,ix in G.items():
                    for don,D in (('own',[r] if kind!='1回目' else []),('other',oth)):
                        for d in D: u=int(f.close[d])-l; add(k+(m,don,f.pos[d]),*mix(a,ia,st(d)[0][u],im(d,u),ix))
print(len(Q),flush=True); X=[]
for a in range(0,len(IN),128):
    C=PL(IN[a:a+128],IM[a:a+128])
    for c in C: j=np.flatnonzero(c[:,16]<.025); j0=j[0] if len(j) else 15; X.append((*pos(c[j0,RA][None])[0],j0 if len(j) else -1))
D=pd.DataFrame(Q,columns=['run','kind','n','ok','pos','lead','t','what','donor','dpos']); D[['x','y','z','j']]=X; D.to_csv(ME/'out/swap.csv',index=False,float_format='%.5g')
