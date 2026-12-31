"""後から: 左の触覚を「接触前の基準値」と「接触で変わった分」に分けて入れ替える（同じ靴下位置の2試行）-> out/base_swap.csv"""
from base import *
rng=np.random.default_rng(3); B0={r:state(r)[:20,LT].mean(0) for r in T.index}; rows=[]
for r,x in T.iterrows():
    ds=rng.permutation(T.index[(T.dom==x.dom)&(T.pos==x.pos)&(T.index!=r)])[:5]; S_=[];I_=[];K=[]
    for l in (10,20,30):
        a,ia=state(r)[x.close-l],image(r,x.close-l); S_.append(a);I_.append(ia);K.append((l,'','元'))
        for d in ds:
            b=state(d)[T.close[d]-l]
            for n,v in (('触覚すべて',b[LT]),('基準値だけ',a[LT]-B0[r]+B0[d]),('接触分だけ',B0[r]+b[LT]-B0[d])): s=a.copy(); s[LT]=v; S_.append(s);I_.append(ia);K.append((l,d,n))
    P=plan(S_,I_); o={k[0]:p for k,p in zip(K,P) if k[2]=='元'}; rows+=[(r,)+k+(p-o[k[0]],) for k,p in zip(K,P) if k[2]!='元']
pd.DataFrame(rows,columns=['r','l','d','m','v']).to_csv(MG/'out/base_swap.csv',index=False,float_format='%.4g')
