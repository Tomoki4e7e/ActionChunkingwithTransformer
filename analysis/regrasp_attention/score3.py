from edit import *
f=pd.read_csv(ME/'succ.csv'); Z=dict(np.load(ME/'succ.npz')); gy,gx=np.mgrid[0:240,0:320]
CX,CY=np.arange(10)*32+16.,np.arange(8)*30+15.
def dseg(o,X,Y):
    a,b=o[:2],o[2:]; ab=b-a; u=np.clip(((X-a[0])*ab[0]+(Y-a[1])*ab[1])/max(ab@ab,1e-6),0,1); return np.hypot(X-a[0]-u*ab[0],Y-a[1]-u*ab[1])
O=f[['xl','yl','xr','yr']].values; own=np.where((f.side=='L').values[:,None],f[['lx','ly']].values,f[['rx','ry']].values); oth=np.where((f.side=='L').values[:,None],f[['rx','ry']].values,f[['lx','ly']].values)
Tg={'open':O,'own':np.c_[own,own],'other':np.c_[oth,oth]}
cov={k:np.array([(dseg(t,gx,gy)<24).reshape(8,30,10,32).mean((1,3)) for t in v]) for k,v in Tg.items()}; cov['near']=np.maximum.reduce([cov['open'],cov['own'],cov['other']])
def pk(m): j=m.reshape(len(m),-1).argmax(1); return np.c_[CX[j%10],CY[j//10]]
def ev(name,M,sel):
    M=np.nan_to_num(M); p=pk(M); s=M/np.maximum(M.sum((1,2),keepdims=True),1e-12); r={}
    for k,t in Tg.items():
        d=np.array([dseg(a,*b) for a,b in zip(t,p)]); fx=np.full(len(f),np.nan)
        for i in np.flatnonzero(sel): q=sel&(f.run!=f.run[i]).values&(f.side==f.side[i]).values; fx[i]=dseg(t[i],*p[q].mean(0)) if q.any() else np.nan
        ok=sel&~np.isnan(d); L=(s*cov[k]).sum((1,2))/cov[k].mean((1,2)); r[k+'_d']=np.median(d[ok]); r[k+'_fix']=np.nanmedian(fx[ok]); r[k+'_in']=(d[ok]<24).mean(); r[k+'_lift']=np.median(L[ok])
    ok=sel; r['near_lift']=np.median(((s*cov['near']).sum((1,2))/cov['near'].mean((1,2)))[ok&~np.isnan(O[:,0])]); r['near_area']=np.nanmedian(cov['near'].mean((1,2))[ok])
    return r
def occ(s,g=''): return np.where((f.side==s).values[:,None,None],Z['occ'+s+g],0)
oc=occ('L')+occ('R'); og=occ('L','g')+occ('R','g'); has=~np.isnan(Z['occL'][:,0,0]); R=[]
for (k,m,ph),_ in f.groupby(['kind','model','ph']):
    s=((f.kind==k)&(f.model==m)&(f.ph==ph)).values
    for n,M in (('encoder',Z['feat']),('attn-arm',Z['arm'].mean(1)),('attn-grip',Z['grip'].mean(1))):
        if n=='attn-grip' and m!='m13': continue
        R.append(dict(map=n,kind=k,model=m,ph=ph,n=s.sum(),runs=f.run[s].nunique(),**ev(n,M,s)))
    q=s&has
    if q.sum():
        for n,M in (('occ-arm',oc),('occ-grip',og)): R.append(dict(map=n,kind=k,model=m,ph=ph,n=q.sum(),runs=f.run[q].nunique(),**ev(n,M,q)))
R=pd.DataFrame(R); R.to_csv(ME/'succ_score.csv',index=False); pd.set_option('display.width',250); print(R.round(2).to_string())
print('\ncorrelation over all success frames approach+last1s of peak vs target; within-run change')
for m in ('m4','m13','guided'):
    s=((f.kind=='success')&(f.model==m)&f.ph.isin(['approach','last1s'])).values
    for n,M in (('encoder',Z['feat']),('attn-arm',Z['arm'].mean(1))):
        p=pk(M); mm=M/M.sum((1,2),keepdims=True); c=np.c_[(mm.sum(1)*CX).sum(1),(mm.sum(2)*CY).sum(1)]
        for k in ('open','own'):
            t=Tg[k]; t=(t[:,:2]+t[:,2:])/2; o=[]
            for q in (p,c):
                D=pd.DataFrame(np.c_[q,t],columns=list('abcd'))[s]; D['g']=f.run[s]+f.side[s]; D=D.dropna(); W=D[list('abcd')]-D.groupby('g')[list('abcd')].transform('mean'); o+=[W.a.corr(W.c),W.b.corr(W.d)]
            print(m,n,k,'within-run corr peak x %.2f y %.2f centroid x %.2f y %.2f'%tuple(o))
print('\nbest of 8 heads: chosen on half the runs, tested on the other half (share of peaks within 24 px minus fixed point share)')
rng=np.random.default_rng(0)
for m in ('m4','m13','guided'):
    for k in ('open','own'):
        s=((f.kind=='success')&(f.model==m)&f.ph.isin(['approach','last1s'])).values&~np.isnan(Tg[k][:,0]); ru=f.run[s].unique(); d=np.array([[dseg(a,*b) for a,b in zip(Tg[k],pk(Z['arm'][:,h]))] for h in range(8)]); a=[];b=[];hs=[]
        for _ in range(200):
            tr=set(rng.permutation(ru)[:len(ru)//2]); u=s&f.run.isin(tr).values; v=s&~f.run.isin(tr).values; h=(d[:,u]<24).mean(1).argmax(); hs.append(h); a.append((d[h,v]<24).mean())
            P=pk(Z['arm'][:,h]); x=[]
            for sd in 'LR':
                U=u&(f.side==sd).values; V=v&(f.side==sd).values; c=P[U]; best=max(np.unique(c,axis=0),key=lambda w:np.mean([dseg(t,*w)<24 for t in Tg[k][U]])); x+=[dseg(t,*best)<24 for t in Tg[k][V]]
            b.append(np.mean(x))
        print(m,k,'head',np.bincount(hs,minlength=8).argmax(),'in24 test %.2f'%np.mean(a),'fixed cell %.2f'%np.mean(b),'all heads',(d[:,s]<24).mean(1).round(2))
print('\nocclusion effect by target (median px of hand / mm of gripper), cells with >30% cover vs rest')
for (k,m,sd),g in f[has].groupby(['kind','model','side']):
    r=[]
    for M in (oc,og):
        for t in ('open','own','other'): r.append(np.nanmedian([M[i][cov[t][i]>.3].max() if (cov[t][i]>.3).any() else np.nan for i in g.index]))
        r.append(np.median([np.median(M[i][cov['near'][i]==0]) for i in g.index])); r.append(np.median([M[i][cov['near'][i]==0].max() for i in g.index]))
    print(k,m,sd,len(g),'hand: open %.1f own %.1f other %.1f elsewhere median %.1f max %.1f | gripper mm: %.2f %.2f %.2f %.2f %.2f'%tuple(r))
print('\nsuccess vs first miss, same offsets (AUC of near lift / opening lift, m13)')
from itertools import product
for m,n,M in [(m,n,M) for m in ('m4','m13') for n,M in (('encoder',Z['feat']),('attn',Z['arm'].mean(1)),('occ',oc))]:
    s=M/np.nansum(M,(1,2),keepdims=True); L=(s*cov['open']).sum((1,2))/cov['open'].mean((1,2)); f['L']=L
    for sd in 'LR':
        g=f[(f.model==m)&(f.side==sd)&f.off.isin([-20,-5])].dropna(subset=['L']); w=g.groupby(['kind','run','pos']).L.mean().reset_index(); a=w[w.kind=='success'].L.values; b=w[w.kind=='miss'].L.values
        if len(b): print(m,n,sd,'success',len(a),'median %.2f'%np.median(a),'miss',len(b),'%.2f'%np.median(b),'AUC %.2f'%np.mean([(x>y)+.5*(x==y) for x,y in product(a,b)]))
