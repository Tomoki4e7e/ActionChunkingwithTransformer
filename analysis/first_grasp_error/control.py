"""後から: 対照。結果が同じ試行どうし（空振り<-別の空振り、把持<-別の把持）の左の接触の入れ替え、強さだけ/パターンだけ、左手側と左の接触を同時に -> out/control.txt"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path
src=Path(__file__).with_name('swap.py').read_text().split("S={'左腕")[0]; exec(src)
G=pd.read_csv(ME/'out/check.csv').set_index('run'); F=F[F.index.isin(G.index[G.good.astype(bool)])]; LT=slice(126,216); out=[]; say=lambda s:(print(s),out.append(s)); K=[];IN=[];IM=[]
def b(v): v=np.asarray(v,float); v=v[np.isfinite(v)]; m=rng.choice(v,(3000,len(v))).mean(1); return f'{v.mean():+.1f} [{np.percentile(m,2.5):+.1f},{np.percentile(m,97.5):+.1f}] n{len(v)}'
c0={r:st(r)[0][:20,LT].mean(0) for r in F.index}
for r in F.index:
    for don in ('miss','ok'):
        ds=[d for d in F.index[(F.pos==F.pos[r])&F[don].astype(bool)] if d!=r]
        if not ds: continue
        for l in (15,30):
            t=int(F.close[r])-l; a,ia=st(r)[0][t],im(r,t); ca=a[LT]-c0[r]
            if don=='miss' or True: K.append((r,don,'-',l,'元')); IN.append(a); IM.append(ia)
            for d in rng.permutation(ds)[:5]:
                u=int(F.close[d])-l; q=st(d)[0][u]; cb=q[LT]-c0[d]; na,nb=np.linalg.norm(ca),np.linalg.norm(cb); xl=int(min(F.oxl[r],F.oxl[d]))-6; L=ia.copy(); L[:,:xl]=im(d,u)[:,:xl]
                for w,v,i,j in (('左の接触',cb,ia,0),('パターンだけ',cb*na/nb,ia,0),('強さだけ',ca*nb/na,ia,0),('左手側+左の接触',cb,L,1),('左手側',ca,L,1)):
                    s=a.copy(); s[LT]=c0[r]+v
                    if j: s[:7]=q[:7]
                    K.append((r,don,d,l,w)); IN.append(s); IM.append(i)
X=[]
for i in range(0,len(IN),128):
    for c in PL(IN[i:i+128],IM[i:i+128]): j=np.flatnonzero(c[:,16]<.025); X.append(pos(c[j[0] if len(j) else 49,RA][None])[0][0])
D=pd.DataFrame(K,columns=['run','don','donor','l','what']); D['x']=X; D=D.join(D[D.what=='元'].drop_duplicates(['run','l']).set_index(['run','l']).x.rename('x0'),on=['run','l']); D['d']=D.x-D.x0; D['o']=np.where(F.miss.astype(bool).reindex(D.run),'空振り','把持'); D.to_csv(ME/'out/control.csv',index=False,float_format='%.5g')
P=D[D.what!='元'].groupby(['run','o','what','don']).d.mean().unstack('don')
for w in ('左の接触','パターンだけ','強さだけ','左手側','左手側+左の接触'):
    e=P.xs(w,level='what')
    for o in ('空振り','把持'): h=e.xs(o,level='o'); q=(h.ok-h.miss); say(f'{w} | {o}の場面: <-把持の {b(h.ok)} | <-空振りの {b(h.miss)} | 差（把持の - 空振りの） {b(q)}')
    q=(e.ok-e.miss); say(f'    全場面での 把持の入力 - 空振りの入力: {b(q)}')
(ME/'out/control.txt').write_text('\n'.join(out)+'\n')
