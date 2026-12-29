"""E+ / G+ on the 12-15..12-20 records (no gripper rule) + close-approach check -> out/confirm.txt"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='2'
from pathlib import Path; import numpy as np,pandas as pd
ME=Path(__file__).resolve().parent; A=ME.parent/'rl_data_audit/out'
c=pd.read_csv(ME/'out/closes.csv'); o=pd.read_csv(A/'closes_all.csv'); o=o[o.n==1].set_index(['run','side']); v=pd.read_csv(A/'labels_v2.csv').set_index('run')
def auc(p,n):
    p,n=np.asarray(p,float),np.asarray(n,float); p,n=p[np.isfinite(p)],n[np.isfinite(n)]
    return ((p[:,None]>n).mean()+.5*(p[:,None]==n).mean()) if len(p) and len(n) else np.nan
rows=[]; M={}
for f in sorted((ME/'m').glob('old__*')):
    _,r,h=f.stem.split('__'); m=dict(np.load(f)); k=o.loc[(r,h)]; c0=min(60,k.close); end=min(c0+k.held,len(m['cut'])); M[r,h]=(m,c0,end); d=dict(run=r,h=h,label=k.label,miss={'empty':1,'none':1,'grasp':0}.get(k.label,np.nan))
    if r in v.index and v.outcome[r]!='unclear' and v.confidence[r]=='high': u=v.outcome[r]; d['ind']=int(not(u in('dressed','both_held') or u=={'L':'left_only','R':'right_only'}[h]))
    for s in ('D','E','E+','G+','Dgrip','touch'):
        x=m[f'{s}_{h}']; w=np.arange(c0+3,min(c0+10,end)); d['w_'+s]=np.nanmean(x[w]) if len(w)>=3 else np.nan; y=x[c0:min(c0+21,end)]
        d['p_'+s]=np.nanmax(np.lib.stride_tricks.sliding_window_view(y,3).min(1)) if len(y)>=3 else np.nan; d['pre_'+s]=np.nanmax(np.lib.stride_tricks.sliding_window_view(x[c0-10:c0],3).min(1))
    rows.append(d)
d=pd.DataFrame(rows); d.to_csv(ME/'out/confirm.csv',index=False,float_format='%.4f'); L=[]
rng=np.random.default_rng(0)
for h in 'RL':
    x=d[d.h==h]; L.append(f'{h}: touch labels {x.label.value_counts().to_dict()}; human/picture labels {x.ind.value_counts().to_dict()}, disagree {int((x.ind.notna()&x.miss.notna()&(x.ind!=x.miss)).sum())}')
    for s in ('D','E','E+','G+','Dgrip','touch'):
        thr=c[(c.grp=='demo_c')&(c.h==h)&(c.label=='grasp')]['p_'+s].quantile(.95); y=x[x.miss.notna()]; b=[]
        for _ in range(1000): i=y.iloc[rng.integers(0,len(y),len(y))]; b.append(auc(i['w_'+s][i.miss==1],i['w_'+s][i.miss==0]))
        n=x[x.ind.notna()]; m1,m0=y[y.miss==1],y[y.miss==0]
        L.append(f"  {s:6s} AUC {auc(m1['w_'+s],m0['w_'+s]):.2f} [{np.nanpercentile(b,2.5):.2f},{np.nanpercentile(b,97.5):.2f}] human/picture {auc(n['w_'+s][n.ind==1],n['w_'+s][n.ind==0]):.2f} | thr {thr:.2f}: found {(m1['p_'+s]>thr).sum()}/{len(m1)} false {(m0['p_'+s]>thr).sum()}/{len(m0)}")
L.append('\nMiss k 3..9 against the 10 steps BEFORE every first close (runs of ④ 12-23/24): AUC; share above the median of the misses, before the close')
R={f.stem:dict(np.load(f)) for f in (ME/'m').glob('real__*')}; f1=c[(c.n==1)&c.tag.isin(R)&c.miss.notna()]
for h in 'RL':
    for s in ('D','E','E+','G+'):
        g=f1[f1.h==h]; mi=np.concatenate([R[r.tag][f'{s}_{h}'][r.close+3:min(r.close+10,r.end)] for r in g[g.miss==1].itertuples()]); pre=np.concatenate([R[r.tag][f'{s}_{h}'][r.close-10:r.close] for r in g.itertuples()]); L.append(f'  {h} {s:3s} AUC {auc(mi,pre):.2f}; before the close above the miss median: {(pre>np.nanmedian(mi)).mean():.2f}')
Path(ME/'out/confirm.txt').write_text('\n'.join(L)); print('\n'.join(L))
