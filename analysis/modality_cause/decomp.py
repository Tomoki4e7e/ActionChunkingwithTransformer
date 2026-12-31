"""段階1,2: 寄与の分解。同じ靴下位置の2試行 r<-d、入力を1種類ずつ無作為順（と逆順）に替える -> out/decomp.csv.gz, out/orig.csv"""
from base import *
import time
LD=(5,10,20,30,45); N=list(MOD)[1:]; PL_=['画像:左手側','画像:開口','画像:右手側','画像:背景']+N; YB=150; rows=[]; org=[]; t0=time.time()
def comp(ia,ib,on,xl,xr):
    o=ia.copy()
    if PL_[0] in on: o[:YB,:xl]=ib[:YB,:xl]
    if PL_[1] in on: o[:YB,xl:xr]=ib[:YB,xl:xr]
    if PL_[2] in on: o[:YB,xr:]=ib[:YB,xr:]
    if PL_[3] in on: o[YB:]=ib[YB:]
    return o
rng=np.random.default_rng(1)
for n,(r,x) in enumerate(T.iterrows()):
    ds=T.index[(T.dom==x.dom)&(T.pos==x.pos)&(T.index!=r)]; S_=[];I_=[];K=[]; ds=rng.permutation(ds)[:3]
    for l in LD:
        t=x.close-l; a,ia=state(r)[t],image(r,t); K.append(('o',l)); S_.append(a); I_.append(ia)
        for d in ds:
            y=T.loc[d]; u=y.close-l; b,ib=state(d)[u],image(d,u); xl=int(min(x.oxl,y.oxl))-6; xr=int(max(x.oxr,y.oxr))+6; od=list(rng.permutation(PL_))
            K.append(('e',l,d)); S_.append(b); I_.append(ib)
            for q,o in enumerate((od,od[::-1])):
                on=set()
                for m in o[:-1]:
                    on.add(m); s=a.copy()
                    for k in on:
                        if k in MOD: s[MOD[k]]=b[MOD[k]]
                    K.append(('p',l,d,q,m,o[-1])); S_.append(s); I_.append(comp(ia,ib,on,xl,xr))
    P=plan(S_,I_); prev=o0=e=None; hand=pos(state(r)[:x.close+1,RA])[:,0]
    for k,p in zip(K,P):
        if k[0]=='o': o0=p; org.append((r,k[1],p,hand[x.close-k[1]]))
        elif k[0]=='e': e=p; prev=(None,)
        else:
            if prev[0]!=k[:4]: prev=(k[:4],o0,0)
            c=prev[2]+1; rows.append((r,k[2],k[1],k[4],p-prev[1])); prev=(k[:4],p,c)
            if c==len(PL_)-1: rows.append((r,k[2],k[1],k[5],e-p))
    if n%40==0: print(n,len(rows),round(time.time()-t0),flush=True)
pd.DataFrame(rows,columns=['r','d','l','m','v']).to_csv(MG/'out/decomp.csv.gz',index=False,float_format='%.4g'); pd.DataFrame(org,columns=['r','l','plan','now']).to_csv(MG/'out/orig.csv',index=False,float_format='%.6g'); print('done',time.time()-t0)
