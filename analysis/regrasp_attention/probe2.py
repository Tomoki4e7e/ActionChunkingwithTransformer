from probe import *; from run import px; f2=pd.read_csv(ME/'score.csv'); TIP={'L':[10,0],'R':[-8,0]}
for m in ('m4','m13'):
    z=dict(np.load(ME/f'probe_{m}.npz')); X=z['X'].astype(np.float32).reshape(len(z['X']),-1); tr=z['sp']=='train'; I=F.reshape(len(F),-1); s=(f.model==m)&(f.ph=='G')
    for sd in 'LR':
        Y=np.array([px(sd,q)+TIP[sd] for q in z['Q']]); vis=(Y[:,1]>0)&(Y[:,0]>0)&(Y[:,0]<320); w=fit(X[tr&vis],Y[tr&vis],z['ep'][tr&vis],[1e-3,1e-2,1e-1,1,10]); y=np.array([px(sd,x)+TIP[sd] for x in [S[r.run][int(r.t)] for r in f[s].itertuples()]])
        rep(f'{m} tip {sd} unseen demos',w(X[~tr&vis]),Y[~tr&vis]); rep(f'{m} tip {sd} robot firm first',w(I[s.values]),y)
