"""5,6: 空振りの試行の1回目の接近に、同じ靴下位置で把持できた試行の入力を入れる（逆も）。計画の狙いの変化 x mm。画像を替えたときは履き口の違いの分（理想の高さの差）を引いた値も出す -> out/swap.txt"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path
ME=Path(__file__).resolve().parent; R=ME.parents[1]; sys.path[:0]=[str(R/'src'),str(R/'analysis/real_1224/ensemble_cause')]
from common import pos,RA; import numpy as np,pandas as pd,cv2,functools; cv2.setNumThreads(2)
from regrasp_reach_eval import Planner; from replay import CK
PL=Planner(CK,'cuda:0'); F=pd.read_csv(ME/'out/first2.csv').dropna(subset=['oxr']).set_index('run'); rng=np.random.default_rng(0)
@functools.lru_cache(None)
def st(r): d=pd.read_csv(R/'output/online'/r/'inference.csv',usecols=[f'observed_{i}' for i in range(216)]+['step']); return d[[f'observed_{i}' for i in range(216)]].to_numpy(np.float32),d.step.to_numpy()
@functools.lru_cache(3000)
def im(r,t): return cv2.cvtColor(cv2.imread(str(R/'output/online'/r/'inputs'/f'{int(st(r)[1][t]):06d}.png')),cv2.COLOR_BGR2RGB)
S={'左腕の関節':list(range(7)),'右腕の関節':list(range(9,16)),'トルク':list(range(18,36)),'右の触覚':list(range(36,126)),'左の触覚':list(range(126,216))}; K=[];IN=[];IM=[]
def add(k,s,i): K.append(k); IN.append(s); IM.append(i)
for base,don in (('miss','ok'),('ok','miss')):
    for r in F.index[F[base].astype(bool)]:
        ds=F.index[(F.pos==F.pos[r])&F[don].astype(bool)]; 
        if not len(ds): continue
        for l in (6,15,30):
            t=int(F.close[r])-l; a,ia=st(r)[0][t],im(r,t); add((base,r,r,l,'元',0.),a,ia)
            for d in rng.permutation(ds)[:4]:
                u=int(F.close[d])-l; b,ib=st(d)[0][u],im(d,u); xl=int(min(F.oxl[r],F.oxl[d]))-6; xr=int(max(F.oxr[r],F.oxr[d]))+6; dI=F.ideal[d]-F.ideal[r]; L=ia.copy(); L[:,:xl]=ib[:,:xl]; M=ia.copy(); M[:,xl:xr]=ib[:,xl:xr]; Q=ia.copy(); Q[:,xr:]=ib[:,xr:]; sl=a.copy(); sl[:7]=b[:7]
                add((base,r,d,l,'画像全体',dI),a,ib); add((base,r,d,l,'左手側（画像+関節）',0.),sl,L); add((base,r,d,l,'靴下と脚の画像',dI),a,M); add((base,r,d,l,'右手側の画像',0.),a,Q); add((base,r,d,l,'すべて',dI),b,ib)
                for n,ix in S.items(): s=a.copy(); s[ix]=b[ix]; add((base,r,d,l,n,0.),s,ia)
X=[]
for a in range(0,len(IN),128):
    for c in PL(IN[a:a+128],IM[a:a+128]): j=np.flatnonzero(c[:,16]<.025); X.append(pos(c[j[0] if len(j) else 49,RA][None])[0][0])
D=pd.DataFrame(K,columns=['base','run','donor','lead','what','dI']); D['x']=X; o=D[D.what=='元'].set_index(['base','run','lead']).x; D=D.join(o.rename('x0'),on=['base','run','lead']); D['d']=D.x-D.x0; D['dc']=D.d-D.dI; D.to_csv(ME/'out/swap.csv',index=False,float_format='%.5g'); out=[]
def b(v): m=rng.choice(v,(3000,len(v))).mean(1); return f'{v.mean():+.1f} [{np.percentile(m,2.5):+.1f},{np.percentile(m,97.5):+.1f}]'
for base,l in (('miss','空振りの場面 <- 把持の入力（下がれば原因側）'),('ok','把持の場面 <- 空振りの入力（上がれば原因側）')):
    e=D[(D.base==base)&(D.what!='元')]; out.append(f'{l} 試行{e.run.nunique()}')
    for w,g in e.groupby('what',sort=False): q=g.groupby('run')[['d','dc']].mean(); out.append(f'  {w}: {b(q.d.to_numpy())}'+(f' | 履き口の差を引く {b(q.dc.to_numpy())}' if g.dI.abs().max()>0 else '')+' | 段階別 '+' '.join(f'{k}前 {h.groupby("run").dc.mean().mean():+.1f}' for k,h in g.groupby('lead')))
print('\n'.join(out)); (ME/'out/swap.txt').write_text('\n'.join(out)+'\n')
