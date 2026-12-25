"""README rules -> prints tables, out/score.csv"""
from edit import *
f=pd.read_csv(ME/'frames.csv'); M=dict(np.load(ME/'maps.npz')); P=pd.read_csv(ME/'plan.csv')
f['cx']=(f.xl+f.xr)/2; f['cy']=(f.yl+f.yr)/2
gy,gx=np.mgrid[0:240,0:320]
def dist(o,X,Y):
    a=np.array(o[:2]);b=np.array(o[2:]);ab=b-a; u=np.clip(((X-a[0])*ab[0]+(Y-a[1])*ab[1])/max(ab@ab,1e-6),0,1); return np.hypot(X-a[0]-u*ab[0],Y-a[1]-u*ab[1])
def up(m): return cv2.resize(m.astype(np.float32),(320,240),interpolation=cv2.INTER_CUBIC).clip(0)
ok=f.xl.notna()
print('frames',len(f),'with opening',ok.sum()); print(f.groupby(['model','phase']).size().unstack())
for k in ('dec','roll','feat'):
    pk=[];l=[]
    for i,r in f.iterrows():
        m=M[k][i]; j=np.unravel_index(m.argmax(),m.shape); p=np.array([j[1]*32+16,j[0]*30+15.]); pk.append(p)
        if not ok[i]: l.append((np.nan,np.nan)); continue
        n=dist(r[['xl','yl','xr','yr']].astype(float).values,gx,gy)<24; cell=n.reshape(8,30,10,32).mean((1,3)); s=m/m.sum(); l.append(((s*cell).sum()/cell.mean(), dist(r[['xl','yl','xr','yr']].astype(float).values,*p)))
    pk=np.array(pk); f[k+'_px'],f[k+'_py']=pk.T; f[k+'_lift'],f[k+'_d']=np.array(l).T
    w=M[k]/M[k].sum((1,2),keepdims=True); f[k+'_mx']=(w.sum(1)*(np.arange(10)*32+16)).sum(1); f[k+'_my']=(w.sum(2)*(np.arange(8)*30+15)).sum(1)
    # fixed point: mean peak of the other runs, same model
    fx=[]
    for i,r in f.iterrows():
        o=f[(f.model==r.model)&(f.run!=r.run)]; fx.append(dist(r[['xl','yl','xr','yr']].astype(float).values,o[k+'_px'].mean(),o[k+'_py'].mean()) if ok[i] else np.nan)
    f[k+'_fix']=fx
f['ph']=f.phase.str.replace('20','')
rm=lambda g,c:g.groupby('run')[c].mean()
for k in ('dec','roll','feat'):
    print('\n==',k,'(run means, median [min,max])')
    for (m,ph),g in f[ok].groupby(['model','ph']):
        a=rm(g,k+'_lift'); print(m,ph,'n',len(g),'runs',g.run.nunique(),'lift %.2f [%.2f,%.2f]'%(a.median(),a.min(),a.max()),'peak-dist %.0f fixed %.0f'%(g[k+'_d'].median(),g[k+'_fix'].median()),'within24 %.2f'%(g[k+'_d']<24).mean())
    for m,g in f[ok].groupby('model'):
        for t,h in (('all',g),('after miss',g[g.ph.isin(['C','D'])])): print(m,t,'corr peak x %.2f y %.2f | centroid x %.2f y %.2f'%tuple(np.corrcoef(h[k+a],h[b])[0,1] for a,b in (('_px','cx'),('_py','cy'),('_mx','cx'),('_my','cy'))), 'sd opening %.1f %.1f'%(h.cx.std(),h.cy.std()))
# plan
P=P.merge(f[['model','run','side','ph']].reset_index().rename(columns={'index':'i'}),on='i'); O=P[P.edit=='orig'].set_index('i'); 
for c in ('px','py','px50','py50'): P['d'+c]=P[c]-P.i.map(O[c])
P['gain']=np.nan
for a in 'xy':
    for d in ((12,-12) if a=='x' else (10,-10)):
        q=P.edit==f'{a}{d:+d}'; P.loc[q,'gain']=P.loc[q,'dp'+a]/d; P.loc[q,'gain50']=P.loc[q,f'dp{a}50']/d
P['mv']=np.hypot(P.dpx,P.dpy); P['g']=P.ph.map({'G':'first-ok','A':'before-miss','C':'after-miss','D':'before-reclose'})
print('\n== gain step30 / step50 (run means median [min,max])')
for (m,g,a),h in P[P.gain.notna()].groupby(['model','g',P.edit.str[0]]):
    b=rm(h,'gain'); print(m,g,a,'n',h.i.nunique(),'runs',len(b),'%.2f [%.2f,%.2f] | %.2f'%(b.median(),b.min(),b.max(),rm(h,'gain50').median()))
print(P[P.gain.notna()].groupby(['model','g','side',P.edit.str[0]]).gain.agg(['mean','count']).unstack().round(2))
print('\n== cover: movement of planned hand (px)'); print(P[P.edit.str.startswith('cover')].groupby(['model','g','edit']).mv.median().unstack().round(1))
f.to_csv(ME/'score.csv',index=False); P.to_csv(ME/'plan_scored.csv',index=False)
