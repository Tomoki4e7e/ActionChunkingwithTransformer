"""Distance of the right hand from the demonstrations' successful pose at the SAME opening height (picture), forward kinematics. -> analyse.txt
expected pose = linear fit of (x forward/up the leg, y sideways toward the leg = +, z up) on the opening's edge height oyr, from the demos' first held closes. e = actual - expected (mm)."""
import numpy as np,pandas as pd; from pathlib import Path; rng=np.random.default_rng(0); L=[]
def pr(*a): print(*a); L.append(' '.join(map(str,a)))
d=pd.read_csv('attempts.csv'); d=d[d.side=='R'].copy(); d['s']=d.src.str[:4]; d['miss']=d.label.isin(['empty','none']); d['hold']=(d.label=='grasp')&(d.held>=60)&(d.run!='eval_m4r2bin_m4r2_trial_12.5cm_10'); d['drel']=d.hy-d.oyr; d['drelx']=d.hx-d.oxr
D=d[(d.s=='demo')&(d.n==1)&d.hold&d.oyr.notna()]; X=np.c_[np.ones(len(D)),D.oyr,D.oyr**2]; E=['ex','ey','ez','ehx','ehy']
for a,b in zip(('px_','py_','pz_','hx','hy'),E):
    w=np.linalg.lstsq(X,D[a],rcond=None)[0]; d[b]=d[a]-np.c_[np.ones(len(d)),d.oyr,d.oyr**2]@w; pr(b,'demo sd',round((D[a]-X@w).std(),1))
def auc(p,x,y):
    a=n=0
    for q in np.unique(p):
        u,v=x[(p==q)&y],x[(p==q)&~y]
        if len(u) and len(v): z=u[:,None]-v; a+=(z>0).sum()+.5*(z==0).sum(); n+=z.size
    return a/n if n else np.nan
def aci(g,f,yc):
    g=g[g[f].notna()]; p,x,y=g.pos.to_numpy(),g[f].to_numpy(),g[yc].to_numpy(bool); I=[np.flatnonzero(p==q) for q in np.unique(p)]; o=[]
    for _ in range(800): i=np.concatenate([rng.choice(k,len(k)) for k in I]); o.append(auc(p[i],x[i],y[i]))
    return f'{auc(p,x,y):.2f} [{np.nanpercentile(o,2.5):.2f},{np.nanpercentile(o,97.5):.2f}]'
F=d[(d.n==1)&(d.miss|d.hold)]; pr('A. first right closes: miss against hold within the same nominal position, AUC (> .5: larger in misses)')
for f in E: pr(' ',f,'| 12-24',aci(F[F.s=='1224'],f,'miss'),'| earlier',aci(F[F.s=='old'],f,'miss'))
G=F.assign(k=np.where(F.miss,'miss','hold')).groupby(['pos','s','k']); pr(G[E].median().round(1).assign(n=G.size()).to_string())
O=F[F.s=='old']; pr('   earlier runs, models with >= 4 misses, ex AUC:')
O=O.assign(m=O.run.str.replace(r'_(normal|trial).*','',regex=True))
for m,g in O.groupby('m'):
    if g.miss.sum()>=4 and g.hold.sum()>=4: pr('  ',m,aci(g,'ex','miss'),'n',int(g.miss.sum()),int(g.hold.sum()))
def trial(A,name):
    A=A.sort_values(['run','n']).copy(); f=A[A.n==1].set_index('run'); ok=f.index[f.miss]; A=A[A.run.isin(ok)]; A['dx']=A.px_-A.run.map(f.px_); A['dy']=A.py_-A.run.map(f.py_); A['dz']=A.pz_-A.run.map(f.pz_)
    B=A[A.n>1].copy(); fh=B[B.hold].groupby('run').n.min(); B['lim']=B.run.map(fh).fillna(10**6); B=B[B.n<=B.lim]; pr(f'B. {name}: runs with a first miss {len(ok)}, re-closes until the first hold {len(B)}, runs that get a hold {len(fh)}')
    R=list(B.run.unique()); by={r:g for r,g in B.groupby('run')}
    for c in ('dx','dy','dz','ex','ey','ez','ehx','ehy','drel','drelx','since','back','pre','tq','otilt','owidth'):
        w=[]; 
        for r in fh.index:
            g=by[r]; a,b=g[g.hold][c],g[~g.hold][c]
            if len(b.dropna()) and a.notna().any(): w.append(a.iloc[0]-b.median())
        # run-weighted medians: hold attempts vs per-run median of failed attempts
        u=np.array([by[r][by[r].hold][c].iloc[0] for r in fh.index]); v=np.array([by[r][~by[r].hold][c].median() for r in R if (~by[r].hold).any()]); w=np.array(w); u,v=u[~np.isnan(u)],v[~np.isnan(v)]
        a=lambda u,v:(u[:,None]>v).mean()+.5*(u[:,None]==v).mean(); o=[a(rng.choice(u,len(u)),rng.choice(v,len(v))) for _ in range(1500)]
        pr(f'  {c:6s} successful {np.median(u):6.1f}  failed (median per run) {np.median(v):6.1f}  AUC {a(u,v):.2f} [{np.percentile(o,2.5):.2f},{np.percentile(o,97.5):.2f}]  | same run, successful - failed: median {np.median(w) if len(w) else np.nan:.1f}, positive {int((w>0).sum())}/{len(w)}')
    B['near']=pd.cut(B.dx,[-200,-5,5,15,200],labels=['back >5 mm','within 5','forward 5-15','forward >15'])
    t=B.groupby('near',observed=False).agg(closes=('hold','size'),holds=('hold','sum'),runs=('run','nunique')); pr('  by displacement along the leg from the first miss:\n'+t.to_string())
    k=B.assign(q=np.where(B.n==2,'2nd','later')).groupby('q').hold.agg(['size','sum']); pr('  attempt number',k.to_dict('index')); k=B.groupby('other_reclosed').hold.agg(['size','sum']); kr=B.groupby('other_reclosed').run.nunique(); pr('  other hand re-closed since the last attempt',k.to_dict('index'),'runs',kr.to_dict())
    s2=B[B.n==2]; pr('  second close only (one per run): dx held',s2[s2.hold].dx.round(0).tolist(),'not held',s2[~s2.hold].dx.round(0).tolist())
    # permutation within runs of which attempt held (accounts for the number of attempts)
    for c in ('dx','ex'):
        q=[(by[r][c].to_numpy(),by[r].hold.to_numpy()) for r in fh.index if len(by[r])>1]; st=np.mean([x[h][0]-np.nanmean(x) for x,h in q]); pm=[np.mean([rng.choice(x)-np.nanmean(x) for x,h in q]) for _ in range(4000)]; pr(f'  {c}: held attempt minus the run mean {st:.1f} mm, random attempt p = {np.mean(np.abs(pm)>=abs(st)):.3f} ({len(q)} runs)')
    return B
B1=trial(d[d.s=='1224'],'12-24'); B2=trial(d[d.s=='old'],'earlier runs'); B1.to_csv('B1.csv',index=False); B2.to_csv('B2.csv',index=False)
T=d[(d.s=='demo')]; f=T[T.n==1].set_index('run'); pr('C. demos: runs with a right first miss',int(f.miss.sum()),'by split',T[(T.n==1)&T.miss].src.value_counts().to_dict())
for r in f.index[f.miss]:
    g=T[T.run==r]; a=f.loc[r]; pr('  ',r,g.src.iloc[0],' '.join(f'{x.label}{x.held}({x.px_-a.px_:+.0f},{x.py_-a.py_:+.0f},{x.pz_-a.pz_:+.0f})' for x in g.itertuples()))
Path('analyse.txt').write_text('\n'.join(L)); d.to_csv('right.csv',index=False)
