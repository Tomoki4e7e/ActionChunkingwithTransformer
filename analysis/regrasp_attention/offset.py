"""measured hand-to-opening offset at first empty close / next close, vs firm first closes"""
from run import *
f=pd.read_csv(ME/'score.csv'); print(events().head(3).to_string()); S={r:next(real_episodes(str(ONLINE/f'eval_{r}'),1))['S'] for r in f.run.unique()}
f=f[f.xl.notna()&f.phase.isin(['A','D','G'])].copy(); H=np.array([px(r.side,S[r.run][int(r.t)+5]) for r in f.itertuples()]); f['ox']=H[:,0]-np.where(f.side=='L',f.xl,f.xr); f['oy']=H[:,1]-np.where(f.side=='L',f.yl,f.yr)
print(f.groupby(['model','side','phase'])[['ox','oy']].agg(['median','std','count']).round(1).to_string())
for (m,s),g in f.groupby(['model','side']):
    b=f[(f.side==s)&(f.phase=='G')][['ox','oy']].median(); A=g[g.phase=='A'].sort_values(['run','t']); D=g[g.phase=='D'].sort_values(['run','t'])
    if len(A)==len(D)>0:
        ea=np.hypot(*(A[['ox','oy']].values-b.values).T); ed=np.hypot(*(D[['ox','oy']].values-b.values).T); print(m,s,'pairs',len(A),'distance from firm-grasp offset: miss %.1f -> re-close %.1f, improved %d'%(np.median(ea),np.median(ed),(ed<ea-3).sum()),'worse',(ed>ea+3).sum(),'|move| %.1f'%np.median(np.hypot(*(D[['ox','oy']].values-A[['ox','oy']].values).T)))
    else: print(m,s,len(A),len(D))
