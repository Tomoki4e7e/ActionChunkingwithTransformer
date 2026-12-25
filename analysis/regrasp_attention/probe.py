"""read-out of opening position: ridge on train demos, tested on unseen demos and robot frames"""
from edit import *
f=pd.read_csv(ME/'score.csv'); F=np.load(ME/'maps.npz')['F'].astype(np.float32); ok=f.xl.notna().values
from run import real_episodes
S={r:next(real_episodes(str(ONLINE/f'eval_{r}'),1))['S'] for r in f.run.unique()}; q=np.array([S[r.run][int(r.t)][ARM['L']+ARM['R'] if isinstance(ARM['L'],list) else np.r_[ARM['L'],ARM['R']]] for r in f.itertuples()])
aj=np.r_[np.arange(18)[ARM['L']],np.arange(18)[ARM['R']]]; out=[]
def fit(X,Y,g,ls):
    mu,sd=X.mean(0),X.std(0)+1e-3; Z=(X-mu)/sd; ym=Y.mean(0); fo=g%5; best=None
    def sol(Z,Y,l): K=Z@Z.T; return Z.T@np.linalg.solve(K+l*np.eye(len(K))*K.trace()/len(K),Y)
    for l in ls:
        e=np.mean([np.abs(Z[fo==k]@sol(Z[fo!=k],Y[fo!=k]-ym,l)+ym-Y[fo==k]).mean() for k in range(5)])
        if best is None or e<best[0]: best=(e,l)
    w=sol(Z,Y-ym,best[1]); return lambda A:(A-mu)/sd@w+ym
def rep(n,p,y): d=np.hypot(*(p-y).T); print(f'{n:34s} n {len(y):4d} median err {np.median(d):5.1f}px  corr x {np.corrcoef(p[:,0],y[:,0])[0,1]:.2f} y {np.corrcoef(p[:,1],y[:,1])[0,1]:.2f}  const {np.median(np.hypot(*(y-y.mean(0)).T)):.1f} bias {(p-y).mean(0).round(1)}')
if __name__=="__main__":
  for m in ("m4","m13"):
    z=dict(np.load(ME/f'probe_{m}.npz')); X=z['X'].astype(np.float32).reshape(len(z['X']),-1); Y=z['Y']; tr=z['sp']=='train'; Q=z['Q'][:,aj]; ls=[1e-3,1e-2,1e-1,1,10]
    pi=fit(X[tr],Y[tr],z['ep'][tr],ls); pj=fit(Q[tr],Y[tr],z['ep'][tr],[1e-5]+ls); r=ok&(f.model==m).values; y=np.c_[(f.xl+f.xr)/2,(f.yl+f.yr)/2]; I=F.reshape(len(F),-1); ph=f.ph.values
    rep(m+' image unseen demos',pi(X[~tr]),Y[~tr]); rep(m+' joints unseen demos',pj(Q[~tr]),Y[~tr])
    for n,s in (('all',r),('first-ok',r&(ph=='G')),('before-miss',r&(ph=='A')),('after-miss C+D',r&np.isin(ph,['C','D']))): rep(f'{m} image robot {n}',pi(I[s]),y[s]); rep(f'{m} joints robot {n}',pj(q[s]),y[s])
    s=r&np.isin(ph,['C','D'])&(f.run!='m4bin_normal_5cm_02').values; rep(f'{m} image after-miss, no dropped-sock run',pi(I[s]),y[s]); rep(f'{m} joints after-miss, no dropped-sock run',pj(q[s]),y[s])
    for k in ('A','C','D'):
        s=r&(ph==k)&(f.run!='m4bin_normal_5cm_02').values; rep(f'{m} image phase {k}',pi(I[s]),y[s])
    s=r&(ph!='G'); e=pi(I[s])-y[s]; print(pd.DataFrame(dict(run=f.run[s].values,ex=e[:,0],ey=e[:,1],err=np.hypot(*e.T),y=y[s][:,1])).groupby('run').median().round(1).to_string())
