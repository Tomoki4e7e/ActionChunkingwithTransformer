import numpy as np,pandas as pd; pd.set_option('display.width',250,'display.max_rows',300,'display.max_columns',40)
d=pd.read_csv('attempts.csv'); d['r']=d.run.str.replace('eval_m4r2bin_m4r2_trial_',''); A=d[(d.src=='1224')&(d.side=='R')].copy()
A['hold']=(A.label=='grasp')&(A.held>=60)&(A.r!='12.5cm_10'); A['miss']=A.label.isin(['empty','none'])
P=['px_','py_','pz_']; F=A[A.n==1]
print('first closes 1224 R'); print(F.assign(k=np.where(F.miss,'miss',np.where(F.hold,'hold','slip'))).groupby(['pos','k'])[P+['ax','ay','az','hx','hy','oxr','oyr','owidth','otilt','close','tq','j1','j2','j3','j4','j5','j6','j7']].median().round(2).to_string())
D=d[d.src.str.startswith('demo')&(d.side=='R')&(d.n==1)&(d.label=='grasp')]; print('demo first'); print(D.groupby('pos')[P+['ax','ay','az','hx','hy','oxr','oyr','owidth']].median().round(2).to_string()); print(D.groupby('pos')[P].std().round(1).to_string())
O=d[(d.src=='old')&(d.side=='R')&(d.n==1)]; O=O.assign(k=np.where(O.label.isin(['empty','none']),'miss',np.where((O.label=='grasp')&(O.held>=60),'hold','oth'))); print('old first'); print(O.groupby(['pos','k'])[P+['hx','hy','oyr']].agg('median').round(1).assign(n=O.groupby(['pos','k']).size()).to_string())
F1=A[A.n==1].set_index('r')[P]; g=A[A.r.isin(F[F.miss].r)].copy()
for a in P: g['d'+a]=g[a]-F1[a].reindex(g.r).values
g['step']=np.nan; g['step']=np.sqrt(sum(g.groupby('r')[a].diff()**2 for a in P)); g['dist1']=np.sqrt(sum(g['d'+a]**2 for a in P))
g['drel']=g.hy-g.oyr; g['drelx']=g.hx-g.oxr
for r,x in g.groupby('r',sort=False): print(r,x.human.iloc[0]); print(x[['n','close','since','held','label','hold','dpx_','dpy_','dpz_','step','back','other_closed','other_label','other_reclosed','drelx','drel','otilt','owidth','oyr','pre','tq']].round(1).head(30).to_string(index=False))
g.to_csv('g.csv',index=False)
