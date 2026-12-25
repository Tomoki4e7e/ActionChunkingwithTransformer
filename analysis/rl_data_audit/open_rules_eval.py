"""Tables of the README section 'Opening rules without RL' from out/open_rules_closes.csv."""
import sys; from pathlib import Path
import numpy as np,pandas as pd
OUT=Path(__file__).resolve().parent/'out'; NONE=10**6; TH=[.3,.4,.5,.6,.7,.8,.9,1.]; MS=[3,5,8,12]; D=[f'd{a:g}_{m}' for a in TH for m in MS]; ALL=['a','b','c']+D
d=pd.read_csv(OUT/'open_rules_closes.csv'); d['nat']=~d.staged&(d.src!='demo'); rng=np.random.default_rng(0)
pd.set_option('display.width',230,'display.max_columns',40,'display.max_rows',200)
def ok(x,r,h=20): return (x[r]<NONE)&(x[r]-x.close<=h)           # miss: decided in time (decide() stops at the recorded opening)
def cens(x,r,h=20): return (x[r]==NONE)&(np.minimum(x.open,x['T'])-x.close<=h)
def wrong(x,r,h=None): t=x[r]; w=t<x.H-20; return w if h is None else w&(t-x.close<=h)
def J(x,r): m,f=x[x.label=='miss'],x[x.label=='firm']; return ok(m[m.n==1],r).mean()-wrong(f,r).mean()
def pick(x):
    m=x[(x.label=='miss')&(x.n==1)]; best=None
    for t in TH:
        for k in MS:
            r=f'd{t:g}_{k}'; y=m[m[r]<NONE]; q=(round(J(x,r),9),-(y[r]-y.close).median() if len(y) else -NONE,t,k)
            if best is None or q>best[0]: best=(q,r)
    return best[1],best[0][0]
def rate(k,n): return f'{k}/{n} ({100*k/n:.0f}%)' if n else '-'
def ci(x,fn,B=2000):       # run-level bootstrap interval of a share
    g=[fn(q) for _,q in x.groupby('run')]; g=np.array([(v.sum(),len(v)) for v in g]); 
    if len(g)<3: return ''
    i=rng.integers(0,len(g),(B,len(g))); s=g[i].sum(1); q=np.nanpercentile(s[:,0]/s[:,1],[2.5,97.5]); return f'[{100*q[0]:.0f}, {100*q[1]:.0f}]'
def table(x,rules,name):
    m,f=x[x.label=='miss'],x[x.label=='firm']; rows=[]
    for r in rules:
        c=r if isinstance(r,str) else r[1]; o=dict(rule=r if isinstance(r,str) else r[0])
        for nm,g in (('first',m[m.n==1]),('later',m[m.n>1])):
            if not len(g): continue
            y=g[g[c]<NONE]; o[f'{nm} <=10']=rate(ok(g,c,10).sum(),len(g)); o[f'{nm} <=20']=rate(ok(g,c).sum(),len(g))+ci(g,lambda q:ok(q,c)); z=~cens(g,c); o[f'{nm} <=20 excl.cens']=rate(ok(g,c).sum(),z.sum()); o[f'{nm} delay']=(y[c]-y.close).median()
        if len(f):
            o['wrong<=60']=rate(wrong(f,c,60).sum(),len(f)); o['wrong hold']=rate(wrong(f,c).sum(),len(f))+ci(f,lambda q:wrong(q,c))
            e=f[(f.end=='open')&~wrong(f,c)]; b=e[c]<e.H; o['release before']=rate(b.sum(),len(e)); o['only after']=rate(((e[c]>=e.H)&(e[c]<NONE)).sum(),len(e)); o['lead']=(e.H-e[c])[b].median()
        rows.append(o)
    print(f'\n--- {name}: runs {x.run.nunique()}, first misses {(m.n==1).sum()}, later misses {(m.n>1).sum()}, firm {len(f)} (end: {f.end.value_counts().to_dict()}, median length {(f.H-f.close).median():.0f})'); t=pd.DataFrame(rows); print(t.to_string(index=False)); return t.assign(group=name)
n=d[d.nat]; st=d[d.staged]; dm=d[d.src=='demo']
print('closes',len(d),'natural runs',n.run.nunique(),'staged',st.run.nunique(),'demos',dm.run.nunique())
# S3
R=np.array(sorted(n.run.unique())); fold=dict(zip(R[np.random.default_rng(1).permutation(len(R))],np.arange(len(R))%5)); n=n.assign(fold=n.run.map(fold)); n['dcv']=NONE; ch=[]
for k in range(5): r,j=pick(n[n.fold!=k]); ch.append((r,round(j,3))); i=n.fold==k; n.loc[i,'dcv']=n.loc[i,r]
rf,jf=pick(n); print('S3 choices per fold',ch,'| on all natural runs',rf,round(jf,3)); BASE=['a','b','c',('d (CV)','dcv')]; T=[table(n,BASE,'natural, S3 held-out')]
for s,g in n.groupby('src'): table(g,BASE,f'natural {s} (S3 held-out)')
fin=[('d '+rf,rf)]; T+=[table(st,['a','b','c']+fin,'staged'),table(dm,['a','b','c']+fin,'unseen demos')]; table(dm[dm.label=='firm'],['a','b','c']+[(q,q) for q in sorted({r for r,_ in ch})],'demos, choices of the folds')
for nm,tr,te in (('S1 choose 12-23, test 12-15..20',n.date=='2026-12-23',n.date<'2026-12-23'),('S2 choose 12-15/16, test 12-20/23',n.date<'2026-12-20',n.date>='2026-12-20')):
    r,j=pick(n[tr]); print('\n',nm,'choice',r,'J train',round(j,3),'J test',{q:round(J(n[te],q),3) for q in ('a','b','c',r)}); T.append(table(n[te],['a','b','c',('d '+r,r)],nm))
def boot(x,rs,B=4000):
    G=[]
    for _,q in x.groupby('run'):
        m=q[(q.label=='miss')&(q.n==1)]; f=q[q.label=='firm']; G.append([len(m),len(f)]+[v for r in rs for v in (ok(m,r).sum(),wrong(f,r).sum())])
    G=np.array(G,float); i=rng.integers(0,len(G),(B,len(G))); s=np.vstack([G.sum(0),G[i].sum(1)]); return np.stack([s[:,2+2*k]/s[:,0]-s[:,3+2*k]/s[:,1] for k in range(len(rs))],1)
b=boot(n,['a','b','c','dcv']); print('\nJ held-out',dict(zip('abcd',b[0].round(3))),'95%',{k:np.percentile(b[1:,i],[2.5,97.5]).round(3).tolist() for i,k in enumerate('abcd')})
for i,k in enumerate('abc'): q=b[:,3]-b[:,i]; print(f'J(d)-J({k}) = {q[0]:.3f} [{np.percentile(q[1:],2.5):.3f}, {np.percentile(q[1:],97.5):.3f}]')
print('\nJ on all natural runs, every (theta, m)'); print(pd.DataFrame([[round(J(n,f"d{t:g}_{m}"),2) for m in MS] for t in TH],index=TH,columns=MS).to_string())
for lab,f in (('first misses opened <= 20',lambda r:ok(n[(n.label=='miss')&(n.n==1)],r).mean()),('natural firm wrong over the hold',lambda r:wrong(n[n.label=='firm'],r).mean()),('demo firm wrong over the hold',lambda r:wrong(dm[dm.label=='firm'],r).mean())): print(lab); print(pd.DataFrame([[round(f(f"d{t:g}_{m}"),2) for m in MS] for t in TH],index=TH,columns=MS).to_string())
def auc(p,q): p,q=p.dropna().values,q.dropna().values; return ((p[:,None]>q).mean()+.5*(p[:,None]==q).mean()) if len(p) and len(q) else np.nan
print('\nAUC of the mean share of post-close plans saying open, k 5-20, miss vs firm')
for nm,g in [('natural first closes',n[n.n==1]),('natural all closes',n),('natural later closes',n[n.n>1]),('staged first',st[st.n==1]),('staged all',st),('demos',dm)]+[(f'natural first {s}',g[g.n==1]) for s,g in n.groupby('src')]+[(f'natural first {s}',g) for s,g in n[n.n==1].groupby('side')]:
    p,q=g[g.label=='miss'].share,g[g.label=='firm'].share; print(f'{nm:24s} AUC {auc(p,q):.2f}  miss {p.notna().sum()} median {p.median():.2f}  firm {q.notna().sum()} median {q.median():.2f}')
pd.concat(T).to_csv(OUT/'open_rules_summary.csv',index=False)
