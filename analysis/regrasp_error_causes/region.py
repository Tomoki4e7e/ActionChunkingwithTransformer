"""後から: 空振り後の画像を縦の帯で 左手側/靴下と脚/右手側 に分け、同じ試行の最初の接近の同じ段階の画像と入れ替える（関節などは元のまま、または左腕の関節も一緒に）-> out/region.csv"""
import re,sys; sys.dont_write_bytecode=True
from pathlib import Path
src=Path(__file__).with_name('swap.py').read_text().split("f=E[E.n==1]")[0]; exec(src)
import cv2
Q=pd.read_csv(ME/'out/cycles.csv'); f=Q[Q.n==1].set_index('run'); key=[]; IN=[]; IM=[]
def comb(ia,ib,xl,xr,reg):
    o=ia.copy()
    if '左' in reg: o[:,:xl]=ib[:,:xl]
    if '中' in reg: o[:,xl:xr]=ib[:,xl:xr]
    if '右' in reg: o[:,xr:]=ib[:,xr:]
    return o
for r,g in Q.groupby('run'):
    g=g.sort_values('n'); re_=g[(g.n>1)&g.prevmiss]
    if not len(re_): continue
    re_=re_.iloc[np.unique(np.linspace(0,len(re_)-1,min(len(re_),6)).astype(int))]
    for x in re_.itertuples():
        for l in (6,10):
            t=int(x.close)-l; u=int(f.close[r])-l; S=st(r)[0]
            if x.topen<=l or S[t,16]<.035 or not np.isfinite(x.oxr) or not np.isfinite(f.oxr[r]): continue
            ia,ib=im(r,t),im(r,u); xl=int(min(x.oxl,f.oxl[r]))-6; xr=int(max(x.oxr,f.oxr[r]))+6
            a=S[t]; b=a.copy(); b[:7]=S[u][:7]; c=a.copy(); c[9:16]=S[u][9:16]
            for w,s,i in (('元のまま',a,ia),('左手側の画像',a,comb(ia,ib,xl,xr,'左')),('靴下と脚の画像',a,comb(ia,ib,xl,xr,'中')),('右手側の画像',a,comb(ia,ib,xl,xr,'右')),('画像全体',a,ib),('左手側の画像+左腕の関節',b,comb(ia,ib,xl,xr,'左')),('右手側の画像+右腕の関節',c,comb(ia,ib,xl,xr,'右'))): key.append((r,x.n,x.ok,l,w)); IN.append(s); IM.append(i)
X=[]
for a in range(0,len(IN),128):
    for c in PL(IN[a:a+128],IM[a:a+128]): j=np.flatnonzero(c[:,16]<.025); X.append(pos(c[j[0] if len(j) else 15,RA][None])[0])
D=pd.DataFrame(key,columns=['run','n','ok','lead','what']); D[['x','y','z']]=X; D.to_csv(ME/'out/region.csv',index=False,float_format='%.5g')
K=['run','n','lead']; b=D[D.what=='元のまま'].set_index(K)[['x','y','z']]; D=D.join(b,on=K,rsuffix='0'); L=[]
for nm,d in (('全部',D),('3回目以降',D[D.n>2])):
    for w,e in d[d.what!='元のまま'].groupby('what',sort=False):
        v=(e.x-e.x0).groupby(e.run).mean().to_numpy(); m=rng.choice(v,(2000,len(v))).mean(1); L.append(f'{nm} {w}: x {v.mean():+.1f} [{np.percentile(m,2.5):+.1f},{np.percentile(m,97.5):+.1f}] 試行{len(v)}')
print('\n'.join(L)); (ME/'out/region.txt').write_text('\n'.join(L)+'\n')
