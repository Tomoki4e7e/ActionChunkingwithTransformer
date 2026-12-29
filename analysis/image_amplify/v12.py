from rep import *
F,I,X,_,K=load('real'); O=[]; rng=np.random.default_rng(0); B=build('R'); W=build('R',raw=True); print(f"map PCs keep {B['var']:.2f}, joints explain {B['r2']:.2f} of map; raw keep {W['var']:.2f}, joints explain {W['r2']:.2f}")
Z=B['P'](F.reshape(len(F),-1)); D=B['dev'](Z,X); RZ=W['P'](I.reshape(len(I),-1)); RD=W['dev'](RZ,X); a=X[:,ARM['R']]; un=lambda z:z/z.std(0).mean()
def loo(x,y):      # leave-one-out ridge scores, closed form; y (n,m)
    x=x-x.mean(0); k=x@x.T; H=k@np.linalg.inv(k+np.trace(k)/len(k)*np.eye(len(k)))+1/len(k); return (y-(y-H@y)/(1-np.diag(H))[:,None])
def aucs(s,y,p=None):
    d=(s[:,None]>s[None]).astype(float); m=(y[:,None]==1)&(y[None]==0)
    if p is not None: m&=p[:,None]==p[None]
    return d[m].mean()
for g in ('trial','other'):
    for lag in (-10,-3,5,10):
        q=((K.src==g)&(K.lag==lag)).to_numpy(); y=(K.kind[q]=='miss').to_numpy().astype(float); ps=K.name[q].str.extract(r'_([0-9.]+)cm')[0].to_numpy(); z=lambda v:(v-v.mean(0))/(v.std(0)+1e-6)
        A_=z(a[q]); S={'arm joints':A_,'map':Z[q],'deviation':D[q],'raw image':RZ[q],'raw deviation':RD[q]}; cat=lambda u:np.c_[A_/np.sqrt(A_.shape[1]),(u-u.mean(0))/np.sqrt(((u-u.mean(0))**2).sum(1).mean())]; S.update({'arm+map':cat(Z[q]),'arm+deviation':cat(D[q])})
        ym=[y]
        for _ in range(500):
            v=y.copy()
            for p in np.unique(ps): i=np.flatnonzero(ps==p); v[i]=y[rng.permutation(i)]
            ym.append(v)
        ym=np.array(ym).T
        for k,x in S.items():
            s=loo(x,ym); au=np.array([aucs(s[:,j],ym[:,j],ps) for j in range(ym.shape[1])]); sc=s[:,0]; dp=(sc[y==1].mean()-sc[y==0].mean())/np.sqrt((sc[y==1].var()+sc[y==0].var())/2)
            O.append(dict(grp=g,lag=lag,inputs=k,auc=aucs(sc,y),auc_same_pos=au[0],null95=np.quantile(au[1:],.95),p=(1+(au[1:]>=au[0]).sum())/501,dprime=dp))
        nd=lambda M,x:np.sqrt((x**2).mean(1)); O.append(dict(grp=g,lag=lag,inputs='size of deviation (no miss labels)',auc=aucs(nd(0,D[q]),y),auc_same_pos=aucs(nd(0,D[q]),y,ps))); O.append(dict(grp=g,lag=lag,inputs='size of raw deviation (no labels)',auc=aucs(nd(0,RD[q]),y),auc_same_pos=aucs(nd(0,RD[q]),y,ps)))
        zz=Z[q]; O.append(dict(grp=g,lag=lag,inputs='share of map variance between miss and firm',auc=((zz[y==1].mean(0)-zz[y==0].mean(0))**2).sum()*y.mean()*(1-y.mean())/zz.var(0).sum()))
o=pd.DataFrame(O); o.to_csv(ME/'out/v12.csv',index=False); print(o.round(3).to_string())
