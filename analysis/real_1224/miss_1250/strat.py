"""Within-session+position association of the first right miss with start features (12.5 cm sessions excluded where outcome is constant), stratified permutation p. Then between the sessions. -> strat.txt"""
import pandas as pd,numpy as np; from pathlib import Path; H=Path(__file__).resolve().parent; rng=np.random.default_rng(0)
f=pd.read_csv(H/'feats.csv'); q=pd.read_csv(H/'rim.csv'); d=f[f.src!='demo'].merge(q[['run','s_droopR','s_mid','c_droopR','c_mid']],on='run'); d['miss']=d.lab.isin(['empty','none']).astype(int); d['g']=d.src+d.pos.astype(str); d['x_rel']=d.x-d.g.map(d.groupby('g').x.mean()); d['near']=d.hy-d.c_mid; o=[]
def stat(v,m,g):
    n=k=0
    for u in np.unique(g):
        a,b=v[(g==u)&(m==1)],v[(g==u)&(m==0)]; a,b=a[np.isfinite(a)],b[np.isfinite(b)]
        if len(a) and len(b): n+=sum((x>b).sum()+.5*(x==b).sum() for x in a); k+=len(a)*len(b)
    return n/k
for c in('s_droopR','c_droopR','s_yl','s_yr','s_tilt','s_mid','near','rely','x','y','z','x-30','x-15','Lxn','Lyn','relx'):
    v,m,g=d[c].to_numpy(float),d.miss.to_numpy(),d.g.to_numpy(); s=stat(v,m,g); P=[]
    for _ in range(3000):
        z=m.copy()
        for u in np.unique(g): i=np.flatnonzero(g==u); z[i]=rng.permutation(z[i])
        P.append(stat(v,z,g))
    o.append(f'{c:9s} within-group AUC {s:.2f} p {np.mean(np.abs(np.array(P)-.5)>=abs(s-.5)-1e-9):.4f} | '+' '.join(f'{u}: miss {np.nanmean(v[(g==u)&(m==1)]) if ((g==u)&(m==1)).any() else np.nan:.1f} hold {np.nanmean(v[(g==u)&(m==0)]) if ((g==u)&(m==0)).any() else np.nan:.1f}' for u in np.unique(g)))
o.append('right end droops > 8 px at the start: '+' '.join(f'{u} {int((x.s_droopR>=8).sum())}/{len(x)} (missed {int(x[x.s_droopR>=8].miss.sum())}, others missed {int(x[x.s_droopR<8].miss.sum())}/{int((x.s_droopR<8).sum())})' for u,x in d.groupby('g')))
t='\n'.join(o); print(t); (H/'strat.txt').write_text(t+'\n')
