"""質問: 右手は開口位置を追えていないのか、左手に引かれているのか。
判定（計算の前に記載）: 傾き = 計画の移動 / 靴下位置の差による本来の移動。開口の傾き < 0.2 なら追えていない。>= 0.2 で左手の傾きも同程度以上なら、追えているが左手に引かれる。
靴下位置が2.5cm以上違う試行（1回目に把持できた試行）から、開口と脚の画像だけ / 左手の情報だけ / 右手側だけ / 全部 を入れる -> out/follow.txt"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path
src=Path(__file__).with_name('swap.py').read_text().split("S={'左腕")[0]; exec(src)
E1=pd.read_csv(ME.parent/'regrasp_error_causes/out/cycles.csv'); LT=slice(126,216); K=[];IN=[];IM=[]; out=[]
c0={r:st(r)[0][:20,LT].mean(0) for r in F.index}; held=F.index[F.ok.astype(bool)]
B=[('1回目',r,int(F.close[r]),F.oxl[r],F.oxr[r],0) for r in F.index]
re_=E1[(E1.n>1)&E1.prevmiss&E1.run.isin(F.index)&E1.oxr.notna()]
for r,g in re_.groupby('run'): B+=[('空振り後',r,int(x.close),x.oxl,x.oxr,int(x.close-x.topen)) for x in g.iloc[np.unique(np.linspace(0,len(g)-1,min(len(g),4)).astype(int))].itertuples()]
for kind,r,c,oxl,oxr,o0 in B:
    ds=held[(F.pos[held]-F.pos[r]).abs()>=2.5]
    for l in (6,15,30):
        t=c-l
        if t<=o0 or st(r)[0][t,16]<.035: continue
        a,ia=st(r)[0][t],im(r,t); K.append((kind,r,'-',c,l,'元',0.)); IN.append(a); IM.append(ia)
        for d in rng.choice(ds,4,replace=False):
            u=int(F.close[d])-l; q,ib=st(d)[0][u],im(d,u); xl=int(min(oxl,F.oxl[d]))-6; xr=int(max(oxr,F.oxr[d]))+6; w=F.ideal[d]-F.ideal[r]
            C=ia.copy(); C[:,xl:xr]=ib[:,xl:xr]; L=ia.copy(); L[:,:xl]=ib[:,:xl]; Q=ia.copy(); Q[:,xr:]=ib[:,xr:]; s=a.copy(); s[:7]=q[:7]; s[LT]=c0[r]+q[LT]-c0[d]; z=a.copy(); z[9:16]=q[9:16]
            for n,v,i in (('開口と脚の画像',a,C),('左手の情報',s,L),('右手側（画像+関節）',z,Q),('全部',q,ib)): K.append((kind,r,d,c,l,n,w)); IN.append(v); IM.append(i)
X=[]
for i in range(0,len(IN),128):
    for c in PL(IN[i:i+128],IM[i:i+128]): j=np.flatnonzero(c[:,16]<.025); X.append(pos(c[j[0] if len(j) else 49,RA][None])[0][0])
D=pd.DataFrame(K,columns=['kind','run','donor','c','l','what','w']); D['x']=X; D=D.join(D[D.what=='元'].set_index(['run','c','l']).x.rename('x0'),on=['run','c','l']); D['d']=D.x-D.x0; D=D[D.what!='元']; D.to_csv(ME/'out/follow.csv',index=False,float_format='%.5g')
R_=sorted(set(D.run)|set(D.donor)); ix={r:i for i,r in enumerate(R_)}; N=len(R_); M=[np.bincount(rng.integers(0,N,N),minlength=N) for _ in range(2000)]
def sl(e):
    a,b,p,q=e.run.map(ix).to_numpy(),e.donor.map(ix).to_numpy(),(e.d*e.w).to_numpy(),(e.w**2).to_numpy(); f=lambda k:(k*p).sum()/(k*q).sum(); m=[f(k[a]*k[b]) for k in M]; return f'{f(np.ones(len(a))):+.2f} [{np.percentile(m,2.5):+.2f},{np.percentile(m,97.5):+.2f}]'
for k,g in D.groupby('kind'):
    out.append(f'{k}（{g.run.nunique()}試行）')
    for n,e in g.groupby('what',sort=False): out.append(f'  {n}: {sl(e)} | 段階 '+' '.join(f'{l}前 {(h.d*h.w).sum()/(h.w**2).sum():+.2f}' for l,h in e.groupby('l')))
print('\n'.join(out)); (ME/'out/follow.txt').write_text('\n'.join(out)+'\n')
