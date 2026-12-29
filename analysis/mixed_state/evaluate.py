"""README 1: AUCs of the mixed-state signals -> out/result.txt"""
from pathlib import Path; import numpy as np,pandas as pd
ME=Path(__file__).resolve().parent; G=ME.parent/'plan_touch_gap'; c=pd.read_csv(G/'out/closes.csv'); oc=pd.read_csv(ME.parent/'rl_data_audit/out/closes_all.csv'); cf=pd.read_csv(G/'out/confirm.csv')
def auc(p,n):
    p,n=np.asarray(p,float),np.asarray(n,float); p,n=p[np.isfinite(p)],n[np.isfinite(n)]; return ((p[:,None]>n).mean()+.5*(p[:,None]==n).mean()) if len(p) and len(n) else np.nan
SG=['M+','J+','T+','Mrec','Trec']; X={f.stem:dict(np.load(f)) for f in (ME/'sig').glob('*.npz')}; PG={}
for t in X:
    f=G/'m'/f'{t}.npz'
    if f.is_file(): PG[t]=dict(np.load(f))
def rows(g):
    if g=='old': q=oc[(oc.n==1)&oc.run.isin(cf.run)].copy(); q['tag']='old__'+q.run; q['h']=q.side; q['end']=q.close+q.held; q['miss']=q.label.map({'empty':1,'none':1,'grasp':0}); q=q.merge(cf[['run','h','ind']],on=['run','h']); return q
    q=c[(c.grp==g)&(c.n==1)].copy(); return q
out=[]; pr=lambda s:(print(s),out.append(s)); rng=np.random.default_rng(0)
def table(g,h,s,src):
    q=rows(g); q=q[(q.h==h)&q.miss.notna()]; q=q[q.tag.isin(src)]
    v=[src[r.tag][f'{s}_{h}'] for r in q.itertuples()]; w=np.array([np.nanmean(x[r.close+3:min(r.close+10,r.end)]) if r.end-r.close>=6 else np.nan for x,r in zip(v,q.itertuples())]); pk=np.array([np.nanmean(x[max(r.close-10,0):r.close]) for x,r in zip(v,q.itertuples())]); m=q.miss.to_numpy()
    st=[x[r.close+3:min(r.close+10,r.end)] for x,r in zip(v,q.itertuples())]; pre=np.concatenate([x[max(r.close-10,0):r.close] for x,r in zip(v,q.itertuples())]); mi=np.concatenate([a for a,k in zip(st,m) if k==1]+[[]]); b=[]
    for _ in range(500): i=rng.integers(0,len(q),len(q)); b.append(auc(w[i][m[i]==1],w[i][m[i]==0]))
    bp=[]
    for _ in range(200): i=rng.integers(0,len(q),len(q)); bp.append(auc(np.concatenate([st[j] for j in i if m[j]==1]+[[]]),np.concatenate([v[j][max(q.close.iloc[j]-10,0):q.close.iloc[j]] for j in i])))
    o=q['ind'].to_numpy(); return f"{auc(w[m==1],w[m==0]):.2f} [{np.nanpercentile(b,2.5):.2f},{np.nanpercentile(b,97.5):.2f}] | no-touch labels {auc(w[o==1],w[o==0]):.2f} | before close {auc(mi,pre):.2f} [{np.nanpercentile(bp,2.5):.2f},{np.nanpercentile(bp,97.5):.2f}]"
for h in 'RL':
    for g in ('trial','other','old'):
        q=rows(g); q=q[(q.h==h)]; pr(f"\n{h} {g}: misses {(q.miss==1).sum()}, firm {(q.miss==0).sum()}   [miss v firm | same, labels without touch | miss v 10 steps before every close]")
        if not (q.miss==1).any(): continue
        for s in SG: pr(f'  {s:5s} {table(g,h,s,X)}')
        if g!='old':
            for s in ('E+','G+'): pr(f'  {s:5s} {table(g,h,s,PG)}   (previous)')
pr('\nungated, every step of the runs of ④: closed steps after any miss (k>=3) v all other steps (AUC), v steps with the hand open / firm')
for h in 'RL':
    for s in SG+['E+','G+']:
        src=PG if s in('E+','G+') else X; a,b,op,fi=[],[],[],[]
        for t in [t for t in X if t.startswith('real')]:
            v=src[t][f'{s}_{h}']; k=np.zeros(len(v),int); g=c[(c.tag==t)&(c.h==h)]
            for r in g.itertuples(): k[r.close:r.end]=1 if r.miss==0 else 3; k[r.close+3:r.end]=2 if r.miss==1 else k[r.close+3:r.end]
            a.append(v[k==2]); b.append(v[(k==0)|(k==1)]); op.append(v[k==0]); fi.append(v[k==1])
        a,b,op,fi=[np.concatenate(z)[::3] for z in (a,b,op,fi)]; d=np.concatenate([src[t][f'{s}_{h}'] for t in X if t.startswith('demo_c')]); th=np.nanquantile(d,.99); pr(f'  {h} {s:5s} all {auc(a,b):.2f} open {auc(a,op):.2f} firm {auc(a,fi):.2f} | demo 99 % {th:.2f}: above in misses {np.mean(a>th):.0%}, other steps {np.mean(b>th):.0%}')
pr('\nmedian by k (12-24)')
for h in 'RL':
    for s in ('M+','J+'):
        for m,n in ((1,'miss'),(0,'firm')):
            q=c[(c.grp=='trial')&(c.n==1)&(c.h==h)&(c.miss==m)]; pr(f'  {h} {s} {n} '+' '.join('%d:%.2f'%(k,np.nanmedian([X[r.tag][f'{s}_{h}'][r.close+k] for r in q.itertuples() if r.close+k<r.end])) for k in range(-10,16,2)))
(ME/'out/result.txt').write_text('\n'.join(out))
