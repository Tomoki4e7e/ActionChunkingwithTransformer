"""robustness and controls of the amplified map: settings, images swapped between runs, transfer between sessions"""

from rep import *; from sklearn.linear_model import Ridge; from sklearn.model_selection import GridSearchCV,GroupKFold
Rf=dict(np.load(SC/'ref.npz')); rng=np.random.default_rng(0); pr=[]; say=lambda *s:(print(*s),pr.append(' '.join(map(str,s))))
def ci(v): v=np.asarray(v,float); q=[rng.choice(v,len(v)).mean() for _ in range(3000)]; return f'{v.mean():+.1f} [{np.percentile(q,2.5):+.1f},{np.percentile(q,97.5):+.1f}]'
fF,fI,fX,fY,fK=load('real'); dF,dI,dX,dY,dK=load('demo'); s=(dK.h=='R').to_numpy(); dF,dI,dX,dY,dK=dF[s],dI[s],dX[s],dY[s],dK[s].reset_index(drop=True); tr=((dK.kind=='clean')&(dK.src=='train')).to_numpy()
ref=lambda K,k:np.stack([Rf[f'{k}_{n}'].astype(np.float32) for n in K.name]); flat=lambda v:v.reshape(len(v),-1); names=dK.name[tr].unique(); fold=dict(zip(rng.permutation(names),np.arange(len(names))%5)); f=np.array([fold.get(n,-1) if t else -1 for n,t in zip(dK.name,tr)])
def make(dv,rv,npc=128,nw=48):   # change maps -> PCs, whitened deviation from the change expected at these joints (inputs: joints now and change since the start)
    m,sd_=dv[tr].mean(0),(dv[tr].std() if dv.shape[1]==14400 else dv[tr].std(0)+1e-3); pc=PCA(npc,random_state=0,svd_solver='randomized').fit((dv[tr]-m)/sd_); zd,zr=pc.transform((dv-m)/sd_),pc.transform((rv-m)/sd_); jd,jr=dX[:,JT],fX[:,JT]
    M=[make_pipeline(StandardScaler(),CLIP,RidgeCV(np.logspace(0,5,11))).fit(jd[tr&(f!=k)],zd[tr&(f!=k)]) for k in range(5)]; E=np.stack([q.predict(jd) for q in M]); ex=E.mean(0); i=np.flatnonzero(f>=0); ex[i]=E[f[i],i]; D=zd-ex; w=PCA(nw,whiten=True,random_state=0).fit(D[tr]); return zd,zr,w.transform(D),w.transform(zr-np.mean([q.predict(jr) for q in M],0)),1-(D[tr]**2).sum()/((zd[tr]-zd[tr].mean(0))**2).sum()
mp=make(flat(dF)-flat(ref(dK,'F')),flat(fF)-flat(ref(fK,'F'))); im=0 #flat(dI)-flat(ref(dK,'I')),flat(fI)-flat(ref(fK,'I'))); say(f'share of the change since the first frame explained by the joints (unseen episodes): map {mp[4]:.2f}')
def loo(x,y): x=x-x.mean(0); k=x@x.T; H=k@np.linalg.inv(k+np.trace(k)/len(k)*np.eye(len(k)))+1/len(k); return (y-(y-H@y)/(1-np.diag(H))[:,None])

a=ARM['R']; pre=(dK.lag<=-3).to_numpy(); t_=tr&pre; js=StandardScaler().fit(dX[t_][:,a]); J=lambda x:np.clip(js.transform(x[:,a]),-4,4); grp=pd.factorize(dK.name[t_])[0]; ps=fK.name.str.extract(r'_([0-9.]+)cm')[0].to_numpy()
fitR=lambda x,y:GridSearchCV(Ridge(),{'alpha':np.logspace(0,6,13)},cv=GroupKFold(5),scoring='neg_mean_squared_error').fit(x,y,groups=grp)
dm,rm=flat(dF)-flat(ref(dK,'F')),flat(fF)-flat(ref(fK,'F')); mj=fitR(J(dX[t_]),dY[t_]); pj=mj.predict(J(fX)); q0=((fK.src=='regrasp')&(fK.lag==5)).to_numpy(); q1=((fK.src=='regrasp')&(fK.lag==-3)).to_numpy(); L=lambda q:np.linalg.norm(fY[q],axis=1)
A2=lambda s,y,m:(s[:,None]>s[None])[(y[:,None]==1)&(y[None]==0)&m].mean(); same=lambda p:p[:,None]==p[None]
def lr(x,y,xt): m=x.mean(0); k=(x-m)@(x-m).T; c=(x-m).T@np.linalg.solve(k+np.trace(k)/len(k)*np.eye(len(k)),y-y.mean()); return (xt-m)@c
say('\nsettings: movement error at close+5 / close-3 minus no-move; swapped = image part taken from another of the 18 misses (500 draws)')
for npc,nw in ((64,24),(64,48),(128,24),(128,48),(128,96),(256,48),(256,96)):
    _,_,Dd,Dr,_=make(dm,rm,npc,nw); g=fitR(np.c_[3*J(dX[t_]),Dd[t_]],dY[t_]); o=[]
    for q in (q0,q1):
        n=L(q); u=np.linalg.norm(g.predict(np.c_[3*J(fX[q]),Dr[q]])-fY[q],axis=1)-n; sw=[(np.linalg.norm(g.predict(np.c_[3*J(fX[q]),Dr[q][rng.permutation(q.sum())]])-fY[q],axis=1)-n).mean() for _ in range(500)]; o.append(f'{ci(u)} swapped {np.mean(sw):+.1f} (as good or better in {np.mean(np.array(sw)<=u.mean()):.0%})')
    c=[]
    for lag in (-3,5):
        tq,oq=[((fK.src==s)&(fK.lag==lag)).to_numpy() for s in ('trial','other')]; y=lambda q:(fK.kind[q]=='miss').to_numpy(float)
        for x,t in ((tq,oq),(oq,tq)): s_=lr(Dr[x],y(x),Dr[t]); c.append(f'{A2(s_,y(t),True):.2f}/{A2(s_,y(t),same(ps[t])):.2f}')
    say(f'  PCs {npc:3d}, whitened {nw:2d}: +5 {o[0]} | -3 {o[1]} || miss v firm, learned in one session set and tested in the other (all/same position) lag -3: 12-24->other {c[0]}, other->12-24 {c[1]}; lag +5: {c[2]}, {c[3]}')
say('no image, shrunk joints prediction at close+5:',{k:ci(np.linalg.norm(k*pj[q0]-fY[q0],axis=1)-L(q0)) for k in (.3,.5,.7,1.)})
(ME/'out/v5.txt').write_text('\n'.join(pr))
