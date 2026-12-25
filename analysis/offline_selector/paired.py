"""paired comparison with the present average in the lag simulation (same demos): reached, fraction of the way"""
from base import *
d=pd.read_csv(OUT/'lagsim.csv'); r=[]
for sc,x in d.groupby('sc'):
    p=x.pivot(index='ep',columns='rule',values='frac'); q=x.pivot(index='ep',columns='rule',values='reached').astype(int); g=np.random.default_rng(0).integers(0,len(p),(2000,len(p)))
    for c in sorted({k.rsplit('|',2)[0]+'|'+k.rsplit('|',1)[1] for k in p.columns if '|' in k}):
        k=[f"{c.split('|')[0]}|{s}|{c.split('|')[1]}" for s in range(3)]; a=(p[k].mean(1)-p['avg']).values; b=(q[k].mean(1)-q['avg']).values; r.append(dict(cfg=c,sc=sc,frac=p[k].mean().mean(),d_frac=a.mean(),lo=np.percentile(a[g].mean(1),2.5),hi=np.percentile(a[g].mean(1),97.5),reached=q[k].sum().tolist(),avg_reached=q['avg'].sum(),d_reached=b.mean(),rlo=np.percentile(b[g].mean(1),2.5),rhi=np.percentile(b[g].mean(1),97.5)))
print(pd.DataFrame(r).round(2).to_string(index=False))
