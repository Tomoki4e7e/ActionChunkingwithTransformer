"""後から: ある入力を、位置ごとに共通の値（学習用教示5本それぞれ→計画を平均）に固定したとき、残りの入力だけで計画がどこを向くか -> out/fix.csv"""
from base import *
Lh=['左腕の関節','左の触覚','左のトルク']; C={**{m:[m] for m in MOD if m!='画像'},'左腕の関節+左の触覚':Lh[:2],'状態すべて':[m for m in MOD if m!='画像']}; rows=[]
rng=np.random.default_rng(2); DN={p:rng.permutation(g.index)[:6] for p,g in T[T.dom=='学習用教示'].groupby('pos')}
for r,x in T.iterrows():
    S_=[];I_=[];K=[]
    for l in (10,20,30):
        a,ia=state(r)[x.close-l],image(r,x.close-l); K.append((l,'元','')); S_.append(a); I_.append(ia)
        for d in [d for d in DN[x.pos] if d!=r][:5]:
            b=state(d)[T.close[d]-l]
            for n,ms in C.items():
                s=a.copy()
                for m in ms: s[MOD[m]]=b[MOD[m]]
                K.append((l,n,d)); S_.append(s); I_.append(ia)
    rows+=[(r,)+k+(p,) for k,p in zip(K,plan(S_,I_))]
pd.DataFrame(rows,columns=['r','l','m','d','x']).to_csv(MG/'out/fix.csv',index=False,float_format='%.6g'); print('done')
