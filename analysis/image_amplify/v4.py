"""controls (first frame, time of day) and a cleaner 'amplified difference': change since the first frame minus the change expected from the joints"""
from rep import *; from sklearn.linear_model import Ridge; from sklearn.model_selection import GridSearchCV,GroupKFold
Rf=dict(np.load(SC/'ref.npz')); rng=np.random.default_rng(0); pr=[]; say=lambda *s:(print(*s),pr.append(' '.join(map(str,s))))
def ci(v): v=np.asarray(v,float); q=[rng.choice(v,len(v)).mean() for _ in range(3000)]; return f'{v.mean():+.1f} [{np.percentile(q,2.5):+.1f},{np.percentile(q,97.5):+.1f}]'
fF,fI,fX,fY,fK=load('real'); dF,dI,dX,dY,dK=load('demo'); s=(dK.h=='R').to_numpy(); dF,dI,dX,dY,dK=dF[s],dI[s],dX[s],dY[s],dK[s].reset_index(drop=True); tr=((dK.kind=='clean')&(dK.src=='train')).to_numpy()
ref=lambda K,k:np.stack([Rf[f'{k}_{n}'].astype(np.float32) for n in K.name]); flat=lambda v:v.reshape(len(v),-1); names=dK.name[tr].unique(); fold=dict(zip(rng.permutation(names),np.arange(len(names))%5)); f=np.array([fold.get(n,-1) if t else -1 for n,t in zip(dK.name,tr)])
def make(dv,rv):   # change maps -> PCs, whitened deviation from the change expected at these joints (inputs: joints now and change since the start)
    m,sd_=dv[tr].mean(0),(dv[tr].std() if dv.shape[1]==14400 else dv[tr].std(0)+1e-3); pc=PCA(128,random_state=0,svd_solver='randomized').fit((dv[tr]-m)/sd_); zd,zr=pc.transform((dv-m)/sd_),pc.transform((rv-m)/sd_); jd,jr=dX[:,JT],fX[:,JT]
    M=[make_pipeline(StandardScaler(),CLIP,RidgeCV(np.logspace(0,5,11))).fit(jd[tr&(f!=k)],zd[tr&(f!=k)]) for k in range(5)]; E=np.stack([q.predict(jd) for q in M]); ex=E.mean(0); i=np.flatnonzero(f>=0); ex[i]=E[f[i],i]; D=zd-ex; w=PCA(48,whiten=True,random_state=0).fit(D[tr]); return zd,zr,w.transform(D),w.transform(zr-np.mean([q.predict(jr) for q in M],0)),1-(D[tr]**2).sum()/((zd[tr]-zd[tr].mean(0))**2).sum()
mp=make(flat(dF)-flat(ref(dK,'F')),flat(fF)-flat(ref(fK,'F'))); im=make(flat(dI)-flat(ref(dK,'I')),flat(fI)-flat(ref(fK,'I'))); say(f'share of the change since the first frame explained by the joints (unseen episodes): map {mp[4]:.2f}, raw image {im[4]:.2f}')
def loo(x,y): x=x-x.mean(0); k=x@x.T; H=k@np.linalg.inv(k+np.trace(k)/len(k)*np.eye(len(k)))+1/len(k); return (y-(y-H@y)/(1-np.diag(H))[:,None])
z=lambda v:(v-v.mean(0))/(v.std(0)+1e-6)
for g in ('trial','other'):
    q=((fK.src==g)&(fK.lag==-3)).to_numpy(); T=np.array([float(Rf['t_'+n]) for n in fK.name[q]]); h=(T-T.min())/3600; y=(fK.kind[q]=='miss').to_numpy(float); say(f'\n{g}: hours of misses {np.round(np.sort(h[y==1]),1).tolist()} | firm {np.round(np.sort(h[y==0]),1).tolist()}')
    for lag in (-3,5,10):
        q=((fK.src==g)&(fK.lag==lag)).to_numpy(); K=fK[q]; y=(K.kind=='miss').to_numpy(float); ps=K.name.str.extract(r'_([0-9.]+)cm')[0].to_numpy(); h=np.array([float(Rf['t_'+n]) for n in K.name])/3600; f0=flat(ref(K,'F')); r0=flat(ref(K,'I'))
        S={'time only':z(np.c_[h,h**2-h.mean()*2*h]),'first frame map':f0,'first frame raw':r0,'map now':flat(fF[q]),'change since first frame (map)':mp[1][q],'amplified (map)':mp[3][q],'change since first frame (raw)':im[1][q],'amplified (raw)':im[3][q]}
        near=(ps[:,None]==ps[None])&(np.abs(h[:,None]-h[None])<1); ym=[y]
        for _ in range(500):
            v=y.copy()
            for p in np.unique(ps): i=np.flatnonzero(ps==p); v[i]=y[rng.permutation(i)]
            ym.append(v)
        ym=np.array(ym).T; say(f' lag {lag:+d}: pairs same position {int(((y[:,None]==1)&(y[None]==0)&(ps[:,None]==ps[None])).sum())}, also within 1 h {int(((y[:,None]==1)&(y[None]==0)&near).sum())}')
        for k,x in S.items():
            sc=loo(x,ym); A2=lambda s,y,m:(lambda w:(s[:,None]>s[None])[w].mean() if w.any() else np.nan)((y[:,None]==1)&(y[None]==0)&m); au=np.array([A2(sc[:,j],ym[:,j],ps[:,None]==ps[None]) for j in range(501)]); say(f'   {k:32s} AUC all {A2(sc[:,0],y,True):.2f}, same position {au[0]:.2f} (p {(1+(au[1:]>=au[0]).sum())/501:.3f}), same position within 1 h {A2(sc[:,0],y,near):.2f}')
        sz=np.sqrt((mp[3][q]**2).mean(1)); say(f"   size of amplified (no labels): all {A2(sz,y,True):.2f}, same position {A2(sz,y,ps[:,None]==ps[None]):.2f}")
# movement
J=lambda x:np.clip(js.transform(x[:,ARM['R']]),-4,4); a=ARM['R']; pre=(dK.lag<=-3).to_numpy(); t_=tr&pre; te=((dK.kind=='clean')&(dK.src!='train')).to_numpy()&pre; js=StandardScaler().fit(dX[t_][:,a]); grp=pd.factorize(dK.name[t_])[0]; s0,s1=mp[0][t_].std(0).mean(),im[0][t_].std(0).mean()
FE={'joints':(lambda j,i:j),'change map+joints':(lambda j,i:np.c_[3*j,mp[i][:]/s0]),}
def feat(k,real): j=J(fX if real else dX); m=mp[1 if real else 0]; d=mp[3 if real else 2]; r=im[3 if real else 2]; return {'joints':j,'change since first+joints':np.c_[3*j,m/s0],'amplified map+joints':np.c_[3*j,d],'amplified raw+joints':np.c_[3*j,r]}[k]
P={}
for k in ('joints','change since first+joints','amplified map+joints','amplified raw+joints'): g=GridSearchCV(Ridge(),{'alpha':np.logspace(0,6,13)},cv=GroupKFold(5),scoring='neg_mean_squared_error').fit(feat(k,0)[t_],dY[t_],groups=grp); P[k]=(g.predict(feat(k,0)[te]),g.predict(feat(k,1)))
say('\nmovement to the next firm close'); by=lambda u,K:pd.Series(u).groupby(K).mean(); e0=by(np.linalg.norm(dY[t_].mean(0)-dY[te],axis=1),dK.name[te].to_numpy()); e={k:by(np.linalg.norm(p[0]-dY[te],axis=1),dK.name[te].to_numpy()) for k,p in P.items()}
for k in P: say(f"  unseen demos {k:28s} {e[k].mean():.1f} mm, minus mean {ci(e[k]-e0)}, minus joints {ci(e[k]-e['joints'])}")
for lag in (-3,5):
    q=((fK.src=='regrasp')&(fK.lag==lag)).to_numpy(); n=np.linalg.norm(fY[q],axis=1); er={k:np.linalg.norm(p[1][q]-fY[q],axis=1) for k,p in P.items()}
    for k,u in er.items(): p=P[k][1][q]; say(f"  robot {q.sum()} at close{lag:+d} {k:28s} minus no-move {ci(u-n)}, minus joints {ci(u-er['joints'])}, cos {np.mean((p*fY[q]).sum(1)/n/np.linalg.norm(p,axis=1)):+.2f}")
(ME/'out/v4.txt').write_text('\n'.join(pr))
