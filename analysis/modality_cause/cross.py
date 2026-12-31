"""段階2: 1種類ずつ相手の種類の値に替える（同じ靴下位置・同じ段階・左手の高さが最も近い2試行）-> out/cross_<受け手>.csv"""
from base import *
from concurrent.futures import ThreadPoolExecutor
YB=150; I4=['画像:左手側','画像:開口','画像:右手側','画像:背景']; st_=[m for m in MOD if m!='画像']; Lh=['左腕の関節','左の触覚','左のトルク','画像:左手側']; Rh=['右腕の関節','右の触覚','右のトルク','画像:右手側']
C={m:[m] for m in I4+st_}; C.update({'画像すべて':I4,'左手の情報すべて':Lh,'右手の情報すべて':Rh,'左腕の関節+左の触覚':Lh[:2],'左腕の関節+左手側の画像':[Lh[0],Lh[3]],'両手の触覚+トルク':['左の触覚','左のトルク','右の触覚','右のトルク'],'状態すべて':st_})
who=sys.argv[1]; rows=[]
for r,x in T[T.dom==who].iterrows():
    S_=[];I_=[];K=[]
    for l in (10,20,30):
        t=x.close-l; a,ia=state(r)[t],image(r,t); K.append((l,'','','元')); S_.append(a); I_.append(ia)
        for dom in (['実機','学習用教示'] if who!='未使用教示' else ['実機','未使用教示']):
            q=T[(T.dom==dom)&(T.pos==x.pos)&(T.index!=r)]
            for d in (q.left-x.left).abs().sort_values().index[:2]:
                y=T.loc[d]; u=y.close-l; b,ib=state(d)[u],image(d,u); xl=int(min(x.oxl,y.oxl))-6; xr=int(max(x.oxr,y.oxr))+6; B={I4[0]:(slice(0,YB),slice(0,xl)),I4[1]:(slice(0,YB),slice(xl,xr)),I4[2]:(slice(0,YB),slice(xr,None)),I4[3]:(slice(YB,None),slice(None))}
                for n,ms in C.items():
                    s=a.copy(); i=ia
                    for m in ms:
                        if m in B:
                            if i is ia: i=ia.copy()
                            i[B[m]]=ib[B[m]]
                        else: s[MOD[m]]=b[MOD[m]]
                    K.append((l,dom,d,n)); S_.append(s); I_.append(i)
    rows+=[(r,)+k+(p,) for k,p in zip(K,plan(S_,I_))]
pd.DataFrame(rows,columns=['r','l','ddom','d','m','x']).to_csv(MG/f'out/cross_{who}.csv',index=False,float_format='%.6g'); print('done',who)
