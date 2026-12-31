"""後からの分析: 履き口基準のずれ、左手の影響、静止時の追従誤差 -> out/extra.txt"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path
ME=Path(__file__).resolve().parent; R=ME.parents[1]; sys.path[:0]=[str(R/'analysis/real_1224/ensemble_cause')]
from common import pos,RA; import numpy as np,pandas as pd; from concurrent.futures import ProcessPoolExecutor
rng=np.random.default_rng(0); out=[]
def say(*a): s=' '.join(map(str,a)); print(s); out.append(s)
Q=pd.read_csv(ME/'out/cycles.csv'); att=pd.read_csv(R/'analysis/real_1224/regrasp/attempts.csv')
def bm(d,c,n=2000):
    r=d.groupby('run')[c].mean().dropna().to_numpy()
    if len(r)<3: return f'{r.mean():+.1f} n{len(r)}'
    b=rng.choice(r,(n,len(r))).mean(1); return f'{r.mean():+.1f} [{np.percentile(b,2.5):+.1f},{np.percentile(b,97.5):+.1f}] n{len(r)}'
def fit(d,y,xs):
    d=d.dropna(subset=[y]+xs); g=[x for _,x in d.groupby('run')]; f=lambda e: np.linalg.lstsq(np.c_[e[xs],np.ones(len(e))],e[y],rcond=None)[0][:-1]
    b=np.array([f(pd.concat([g[i] for i in rng.integers(0,len(g),len(g))])) for _ in range(400)]); return ' '.join(f'{x} {v:+.2f} [{l:+.2f},{h:+.2f}]' for x,v,l,h in zip(xs,f(d),*np.percentile(b,[2.5,97.5],axis=0)))+f' n{len(d)}'
Q=Q.rename(columns={'Lx':'left_mm'}); Q['cuff_mm']=-3.0*Q.oyr
h=Q[(Q.n==1)&Q.ok]; p=np.polyfit(h.oyr.dropna(),h.hx[h.oyr.notna()],1); say(f'把持できた最初の閉じ: 手の高さ = {p[0]:.2f} mm/px x 履き口の縦位置 + {p[1]:.0f}（この傾きを履き口のmm換算に使う）')
Q['rel']=Q.hx-np.polyval(p,Q.oyr); pl=np.polyfit(h.oyr.dropna(),h.left_mm[h.oyr.notna()],1); Q['Lrel']=Q.left_mm-np.polyval(pl,Q.oyr); Q['cuff_mm']=np.polyval(p,Q.oyr)-p[1]
g=[('1回目 把持',(Q.n==1)&Q.ok),('1回目 空振り',(Q.n==1)&Q.miss),('2回目 空振り',(Q.n==2)&Q.prevmiss&Q.miss),('3回目以降 空振り',(Q.n>2)&Q.prevmiss&Q.miss),('閉じ直し 把持',(Q.n>1)&Q.prevmiss&Q.ok)]
say('\n履き口の位置から期待される高さとの差（mm, + = 脚の上）: 右手 / 左手')
for n,m in g: say(f'  {n}: 右手 {bm(Q[m],"rel")} | 左手 {bm(Q[m],"Lrel")}')
f=Q[Q.n==1].set_index('run'); w=Q.join(f[['rel','Lrel','hx','cuff_mm','left_mm','miss']],on='run',rsuffix='1'); w=w[(w.n>1)&w.prevmiss&w.miss1]
for c in ('rel','Lrel','hx','cuff_mm','left_mm'): w['d_'+c]=w[c]-w[c+'1']
say('同じ試行の中の変化（1回目の空振り→）'); 
for n,m in (('2回目',w.n==2),('3回目以降',w.n>2),('次が空振り',w.miss),('次が把持',w.ok)): say(f'  {n}: 右手 {bm(w[m],"d_hx")} | 履き口 {bm(w[m],"d_cuff_mm")} | 履き口基準の右手 {bm(w[m],"d_rel")} | 左手 {bm(w[m],"d_left_mm")}')
say('\n右手の高さ ~ 左手の高さ + 履き口（回帰の傾き, mm/mm）'); D=att[(att.side=='R')&att.src.str.startswith('demo')].copy()
L=att[(att.side=='L')&att.src.str.startswith('demo')].sort_values('close')
def left(r): x=L[(L.run==r.run)&(L.close<=r.close)]; return x.px_.iloc[-1] if len(x) else np.nan
D['left_mm']=[left(r) for r in D.itertuples()]; D['hx']=D.px_; D['cuff_mm']=p[0]*D.oyr; D=D[(D.n==1)&(D.label=='grasp')]
say('  教示 1回目 把持（左手は左の閉じた時の高さ）:',fit(D,'hx',['left_mm','cuff_mm']),'| 相関 右-左 %.2f, 右-履き口 %.2f'%(D[['hx','left_mm']].corr().iloc[0,1],D[['hx','cuff_mm']].corr().iloc[0,1]))
for n,m in (('実機 1回目',Q.n==1),('実機 1回目 12-24のみ',(Q.n==1)&(Q.sess=='12-24')),('実機 閉じ直し',(Q.n>1)&Q.prevmiss)): e=Q[m]; say(f'  {n}:',fit(e,'hx',['left_mm','cuff_mm']),'| 相関 右-左 %.2f, 右-履き口 %.2f'%(e[['hx','left_mm']].corr().iloc[0,1],e[['hx','cuff_mm']].corr().iloc[0,1]))
def auc(a,b): a,b=a.dropna().to_numpy(),b.dropna().to_numpy(); return (a[:,None]>b).mean()+.5*(a[:,None]==b).mean()
F=Q[Q.n==1]
for c,n in (('Lrel','左手（履き口基準）'),('rel','右手（履き口基準）'),('left_mm','左手の高さ'),):
    e=F.copy(); e['v']=e[c]-(e.groupby('pos')[c].transform('mean') if c=='left_mm' else 0); b=[auc(x.v[x.miss],x.v[x.ok]) for x in (e.sample(len(e),replace=True,random_state=i) for i in range(1000))]; say(f'  1回目の空振りと把持の区別 AUC {n}: {auc(e.v[e.miss],e.v[e.ok]):.2f} [{np.percentile(b,2.5):.2f},{np.percentile(b,97.5):.2f}]')
for s,e in F[F.pos==12.5].groupby('sess'): say(f'  12.5cm {s}: 履き口の縦 {e.oyr.median():.1f} px, 左手 {e.left_mm.median():.0f}, 右手 {e.hx.median():.0f}, 履き口基準 右 {e.rel.median():+.0f} 左 {e.Lrel.median():+.0f}, 空振り {int(e.miss.sum())}/{len(e)}')
def track(r):
    d=pd.read_csv(R/'output/online'/r/'inference.csv',usecols=[f'observed_{i}' for i in range(18)]+[f'predicted_{i}' for i in range(18)]); H=pos(d[[f'observed_{i}' for i in range(9,16)]].to_numpy()); C=pos(d[[f'predicted_{i}' for i in range(9,16)]].to_numpy()); w=d.observed_16.to_numpy(); v=np.r_[np.linalg.norm(H[5:]-H[:-5],axis=1)/5,[9]*5]; o=[]
    dv=np.r_[(C[5:]-C[:-5])[:,0]/5,[9]*5]
    for nm,m in (('静止 開',(v<.5)&(w>.035)),('下降 開',(dv<-1)&(w>.035)),('上昇 開',(dv>1)&(w>.035))):
        k=np.flatnonzero(m[:-6]); k=k[k>5]
        if len(k)>5: e=C[k]-H[k+1]; dq=np.rad2deg((d[[f'predicted_{i}' for i in range(9,16)]].to_numpy()[k]-d[[f'observed_{i}' for i in range(9,16)]].to_numpy()[k+1]).mean(0)); o.append((r,nm,*e.mean(0),len(k),*dq))
    return o
with ProcessPoolExecutor(6) as ex: T=pd.DataFrame([x for y in ex.map(track,sorted(Q.run.unique())) for x in y],columns=['run','k','x','y','z','m']+[f'q{i}' for i in range(1,8)])
say('\n指令 - 1ステップ後の実測（右手, mm）'); 
for k,d in T.groupby('k'): say(f'  {k}: x {bm(d,"x")} y {bm(d,"y")} z {bm(d,"z")} | 関節（度） '+' '.join(f'j{i} {d[f"q{i}"].mean():+.2f}' for i in range(1,8)))
Q.to_csv(ME/'out/cycles2.csv',index=False,float_format='%.5g'); (ME/'out/extra.txt').write_text('\n'.join(out)+'\n')
