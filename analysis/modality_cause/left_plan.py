"""依頼者の質問: 左の触覚を同じ靴下位置の別の試行のものに替えたとき、左手の計画と右手の計画はそれぞれどれだけ動くか。
左右とも、元の計画で右手が閉じる時点（同じ計画内の時刻）の位置で比べる。右手の動きが左手の2倍以上で、比の95%区間が1をまたがなければ「主に右手だけが動く」-> out/left_plan.txt"""
from base import *
rng=np.random.default_rng(4); rows=[]; out=[]; say=lambda s:(print(s),out.append(s))
for r,x in T.iterrows():
    ds=rng.permutation(T.index[(T.dom==x.dom)&(T.pos==x.pos)&(T.index!=r)])[:4]; S_=[];I_=[];K=[]
    for l in (10,20,30):
        a,ia=state(r)[x.close-l],image(r,x.close-l); S_.append(a);I_.append(ia);K.append((l,''))
        for d in ds: s=a.copy(); s[LT]=state(d)[T.close[d]-l][LT]; S_.append(s);I_.append(ia);K.append((l,d))
    A=PL([np.asarray(s,np.float32) for s in S_],I_)
    for k,q in zip(K,A):
        if k[1]=='': j=np.flatnonzero(q[:,16]<.025); j=j[0] if len(j) else 49
        p=(pos(q[j,:7][None],'L')[0],pos(q[j,RA][None])[0])
        if k[1]=='': o=p
        else: rows.append((r,x.dom,*k,p[0][0]-o[0][0],p[1][0]-o[1][0],np.linalg.norm(p[0]-o[0]),np.linalg.norm(p[1]-o[1]),T.left[k[1]]-x.left))
D=pd.DataFrame(rows,columns=['r','dom','l','d','L','R','L3','R3','dl']); D.to_csv(MG/'out/left_plan.csv',index=False,float_format='%.4g')
for k,g in D.groupby('dom'):
    q=g.assign(a=g.L**2,b=g.R**2,n=1.).groupby('r')[['a','b','n','L3','R3']].sum().to_numpy(); i=rng.integers(0,len(q),(3000,len(q))); m=q[i].sum(1); f=lambda v:(np.sqrt(v[...,0]/v[...,2]),np.sqrt(v[...,1]/v[...,2]),np.sqrt(v[...,1]/v[...,0]),v[...,3]/v[...,2],v[...,4]/v[...,2]); b,c=f(q.sum(0)),f(m); s=lambda j:f'{b[j]:.1f} [{np.percentile(c[j],2.5):.1f},{np.percentile(c[j],97.5):.1f}]'
    say(f'{k} n{len(q)}: 脚に沿った動きの大きさ（二乗平均の平方根 mm）左手 {s(0)} 右手 {s(1)} 比 {s(2)} | 3次元の平均距離 左手 {s(3)} 右手 {s(4)} | 入れた触覚の試行の左手の位置の差への係数 左手 {(g.L*g.dl).sum()/(g.dl**2).sum():+.2f} 右手 {(g.R*g.dl).sum()/(g.dl**2).sum():+.2f}')
(MG/'out/left_plan.txt').write_text('\n'.join(out)+'\n')
