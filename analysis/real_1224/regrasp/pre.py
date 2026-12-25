"""Touch in the 4 steps BEFORE closing (norm of the change from the start of the run; 'contact before closing') -> pre.txt; also a run-level test of the drift"""
import numpy as np,pandas as pd; from pathlib import Path; rng=np.random.default_rng(0); L=[]
def pr(*a): print(*a); L.append(' '.join(map(str,a)))
d=pd.read_csv('right.csv'); F=d[(d.n==1)&(d.miss|d.hold)]
g=F.assign(k=np.where(F.miss,'miss','hold')).groupby(['s','pos','k']).pre; pr(g.quantile([.25,.5,.75]).unstack().round(0).assign(n=g.size()).to_string())
def auc(x,y): z=x[:,None]-y; return (z>0).mean()+.5*(z==0).mean()
for s in ('1224','old','demo'):
    q=F[F.s==s]; T=1000
    for nm,p in (('all',q),('5-10',q[q.pos<=10]),('12.5-15',q[q.pos>10])):
        x,y=p[p.miss].pre.dropna().to_numpy(),p[p.hold].pre.dropna().to_numpy()
        if len(x)>2 and len(y)>2: pr(s,nm,'AUC miss<hold',round(1-auc(x,y),2),f'pre<{T}: miss {(x<T).sum()}/{len(x)}, hold {(y<T).sum()}/{len(y)}')
for n,f in (('12-24','B1.csv'),('earlier','B2.csv')):
    b=pd.read_csv(f); b['lo']=b.pre<1000; pr(n,'re-closes: low touch before',b.groupby('lo').hold.agg(['size','sum']).to_dict('index'))
    # run-level: is the share of re-closes with dx>5 different for runs that finally hold; and rate difference with run-permuted 'forward' flags (cluster bootstrap)
    b['fw']=b.dx>5; R=[x for _,x in b.groupby('run')]; f=lambda z:(z[~z.fw].hold.mean()-z[z.fw].hold.mean()); o=[f(pd.concat([R[i] for i in rng.integers(0,len(R),len(R))])) for _ in range(2000)]
    pr(n,'hold rate not-forward (dx<=5)',f'{b[~b.fw].hold.sum()}/{(~b.fw).sum()}','forward',f'{b[b.fw].hold.sum()}/{b.fw.sum()}','difference',round(f(b),3),'cluster 95 %',np.nanpercentile(o,[2.5,97.5]).round(3))
    b['eo']=b.ex>10; c=b[b.ex.notna()]; R=[x for _,x in c.groupby('run')]; f2=lambda z:(z[~z.eo].hold.mean()-z[z.eo].hold.mean()); o=[f2(pd.concat([R[i] for i in rng.integers(0,len(R),len(R))])) for _ in range(2000)]
    pr(n,'hold rate by ex<=10 mm',f'{c[~c.eo].hold.sum()}/{(~c.eo).sum()}','ex>10',f'{c[c.eo].hold.sum()}/{c.eo.sum()}','difference',round(f2(c),3),np.nanpercentile(o,[2.5,97.5]).round(3))
    pr(n,'drift: median dx at the 2nd close, last failed close per run',b[b.n==2].dx.median().round(1),b[~b.hold].groupby('run').dx.last().median().round(1),'runs whose 2nd close is further forward',int((b[b.n==2].dx>0).sum()),'/',int((b.n==2).sum()))
q=d[(d.s=='1224')&(d.pos==12.5)]; f=q[q.n==1].set_index('run').px_; h=q[q.hold&(q.n>1)].groupby('run').first(); pr('12.5 cm: first held re-close minus first close, x mm',(h.px_-f.reindex(h.index)).round(0).tolist())
# opening movement while the left holds
b=pd.read_csv('B1.csv'); y0=d[(d.s=='1224')&(d.n==1)].set_index('run').oyr; b['doy']=b.oyr-b.run.map(y0); pr('opening moved up in the picture since the first miss (px): last failed per run median',b[~b.hold].groupby('run').doy.last().median())
for s,m in (('1224',10**6),):
    a=d[(d.s==s)&(d.n==1)&(d.pos>=12.5)]; pr(a.groupby(['pos','miss'])[['ex','ey','ez','ehx','ehy','drel','drelx','pre','tq','speed','ax','ay','az','owidth','otilt','j7']].median().round(2).T.to_string())
Path('pre.txt').write_text('\n'.join(L))
