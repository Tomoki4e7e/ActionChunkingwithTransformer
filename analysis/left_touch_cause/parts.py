"""3 触覚の成分ごとの入れ替え（つかんだ直後 t0+5 と、右が閉じる20前。同じ靴下位置の3試行）-> out/parts.csv"""
from b import *
rng=np.random.default_rng(6); B0={r:state(r)[:20,LT].mean(0) for r in T.index}; rows=[]; ax=np.arange(90)%3
who=sys.argv[1]
for r,x in T[T.dom==who].iterrows():
    ds=rng.permutation(T.index[(T.dom==x.dom)&(T.pos==x.pos)&(T.index!=r)])[:3]; S_=[];I_=[];K=[]
    for w in ('直後','20前'):
        f=lambda q:state(q)[T.t0[q]+5 if w=='直後' else T.close[q]-20]; t=x.t0+5 if w=='直後' else x.close-20; a,i=f(r),image(r,t); c=a[LT]-B0[r]; S_.append(a);I_.append(i);K.append((w,'','元'))
        for d in ds:
            e=f(d)[LT]-B0[d]; nc,ne=np.linalg.norm(c),np.linalg.norm(e); sh=np.where(ax<2,e,c); no=np.where(ax==2,e,c)
            for n,v in (('すべて',B0[d]+e),('基準値',B0[d]+c),('強さだけ',B0[r]+c*ne/nc),('型だけ',B0[r]+e*nc/ne),('せん断だけ',B0[r]+sh),('法線だけ',B0[r]+no)): s=a.copy(); s[LT]=v; S_.append(s);I_.append(i);K.append((w,d,n))
    L_,R_=ends(raw(S_,I_)); o={k[0]:(l,q) for k,l,q in zip(K,L_,R_) if k[2]=='元'}; rows+=[(r,*k,l-o[k[0]][0],q-o[k[0]][1]) for k,l,q in zip(K,L_,R_) if k[2]!='元']
pd.DataFrame(rows,columns=['r','w','d','m','dl','dr']).to_csv(LC/f'out/parts_{who}.csv',index=False,float_format='%.4g'); print('done',who)
