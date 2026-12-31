"""1 順序 -> out/order.txt"""
import pandas as pd,numpy as np
from pathlib import Path
LC=Path(__file__).resolve().parent; A=LC.parent; rng=np.random.default_rng(0); out=[]; say=lambda s:(print(s),out.append(s))
F=pd.read_csv(A/'first_grasp_error/out/first2.csv').set_index('run'); G=pd.read_csv(A/'first_grasp_error/out/demo.csv').set_index('run'); pos=pd.concat([F.pos,G.pos]); cuff=-2.58*pd.concat([F.oyr,G.oyr]); day=pd.Series({r:(str(F.sess[r]) if r in F.index else r[:10]) for r in pos.index})
def z(e,cs,by): return e[cs]-e.groupby(by)[cs].transform('mean')
def ols(e,y,xs,by,nb=1000):
    e=e.dropna(subset=[y]+xs); p=e[by].astype('category').cat.codes.to_numpy(); V=e[xs+[y]].to_numpy(float); q=p.max()+1
    def f(i): v=V[i];c=p[i];n=np.bincount(c,minlength=q).clip(1);v=v-np.stack([np.bincount(c,v[:,j],minlength=q)/n for j in range(v.shape[1])],1)[c];return np.linalg.lstsq(v[:,:-1],v[:,-1],rcond=None)[0],np.corrcoef(v[:,0],v[:,-1])[0,1]
    b,r=f(np.arange(len(V))); m=[f(rng.integers(0,len(V),len(V))) for _ in range(nb)]; q1=np.percentile([x[0][0] for x in m],[2.5,97.5]); q2=np.percentile([x[1] for x in m],[2.5,97.5]); return f'{b[0]:+.2f} [{q1[0]:+.2f},{q1[1]:+.2f}] 相関{r:+.2f} [{q2[0]:+.2f},{q2[1]:+.2f}] n{len(e)}'
for k in ('実機','学習用教示','未使用教示'):
    X=pd.read_csv(LC/f'out/trace_{k}.csv'); X['sL']=X.pl-X.pl0; X['sR']=X.pr-X.pr0; X['pos']=X.r.map(pos)
    g0=X[X.a==5].set_index('r'); ge=X[X.l==0].set_index('r'); W=pd.DataFrame({'pos':pos,'cuff':cuff,'day':day}).loc[g0.index]; W['pd']=W.pos.astype(str)+W.day
    for c in ('L','sL','sR'): W[c+'0'],W[c+'e']=g0[c],ge[c]
    W['nt0']=g0.pl0-g0.L; W['D']=W.Le-W.L0; W['dsR']=W.sRe-W.sR0; W['dsL']=W.sLe-W.sL0
    m=X[(X.l<=X.groupby('r').l.transform('max'))]; 
    say(f'■ {k} n{len(W)}  D 平均 {W.D.mean():+.1f} SD(位置内) {z(W,["D"],"pos").D.std():.1f} mm | s_L SD 直後 {z(W,["sL0"],"pos").sL0.std():.1f} 最後 {z(W,["sLe"],"pos").sLe.std():.1f} | s_R SD 直後 {z(W,["sR0"],"pos").sR0.std():.1f} 最後 {z(W,["sRe"],"pos").sRe.std():.1f}')
    say(f'  P: 直後の s_L -> その後の D: {ols(W,"D",["sL0"],"pos")}\n     つかんだ位置・触覚以外の計画・開口で補正: {ols(W,"D",["sL0","L0","nt0","cuff"],"pos")}\n     同じ日の中: {ols(W,"D",["sL0"],"pd")}\n     直後の s_R -> D: {ols(W,"D",["sR0"],"pos")}\n     触覚以外の計画(直後) -> D: {ols(W,"D",["nt0","sL0"],"pos")}\n     直後の s_R -> 最後の s_R（触覚の影響は直後に決まっているか）: {ols(W,"sRe",["sR0"],"pos")}')
    say(f'  Q: D -> s_R の増分: {ols(W,"dsR",["D"],"pos")}\n     直後の s_R, s_L で補正: {ols(W,"dsR",["D","sR0","sL0"],"pos")}\n     D -> s_L の増分（補正あり）: {ols(W,"dsL",["D","sL0","sR0"],"pos")}\n     D -> 最後の s_R: {ols(W,"sRe",["D"],"pos")}')
    lo=W[(W.D-W.groupby("pos").D.transform("mean")).abs()<15]; say(f'     D の差を±15mm以内にそろえる: D -> s_R の増分 {ols(lo,"dsR",["D","sR0","sL0"],"pos")}')
    # 増分のラグ回帰（6ステップ刻み）
    X=X.sort_values(['r','t']); g=X[(X.l%6==0)&(X.l%3==0)].copy(); h=g.groupby('r')
    for c in ('L','sL','sR'): g['d'+c]=h[c].diff()
    h=g.groupby('r')
    for c in ('L','sL','sR'): g['p'+c]=h['d'+c].shift(1); g['v'+c]=h[c].shift(1)
    g['lb']=g.l.clip(upper=60); 
    def lag(y,xs):
        e=g.dropna(subset=[y]+xs).copy(); c=[y]+xs
        for _ in range(4): e[c]=e[c]-e.groupby('lb')[c].transform('mean'); e[c]=e[c]-e.groupby('r')[c].transform('mean')
        V=[q[xs+[y]].to_numpy() for _,q in e.groupby('r')]; f=lambda i:np.linalg.lstsq(np.concatenate([V[j] for j in i])[:,:-1],np.concatenate([V[j] for j in i])[:,-1],rcond=None)[0][0]; m=[f(rng.integers(0,len(V),len(V))) for _ in range(500)]; return f'{f(range(len(V))):+.3f} [{np.percentile(m,2.5):+.3f},{np.percentile(m,97.5):+.3f}] 区間{len(e)}'
    say(f'  増分の前後: 直前の s_L の値 -> 次の移動 {lag("dL",["vsL","pL"])} | 直前の s_L の増分 -> 次の移動 {lag("dL",["psL","pL"])}\n              直前の移動 -> 次の s_L の増分 {lag("dsL",["pL","psL"])} | 直前の移動 -> 次の s_R の増分 {lag("dsR",["pL","psR"])}')
(LC/'out/order.txt').write_text('\n'.join(out)+'\n')
