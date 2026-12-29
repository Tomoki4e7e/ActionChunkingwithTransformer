from rep import *
F,I,Xr,Yr,Kr=load('real'); rng=np.random.default_rng(0); pr=[]; say=lambda *s:(print(*s),pr.append(' '.join(map(str,s))))
def ci(v): v=np.asarray(v,float); q=[rng.choice(v,len(v)).mean() for _ in range(3000)]; return f'{v.mean():+.1f} [{np.percentile(q,2.5):+.1f},{np.percentile(q,97.5):+.1f}]'
class Film(torch.nn.Module):   # joints modulate the position-keeping map, then spatial soft-argmax -> movement
    def __init__(s,n):
        super().__init__(); N=torch.nn; s.n=n; s.c=N.Conv2d(512,32,1); s.f=N.Sequential(N.Linear(n,64),N.ReLU(),N.Linear(64,64)); s.k=N.Conv2d(32,16,3,padding=1); s.o=N.Sequential(N.Dropout(.3),N.Linear(48+n,64),N.ReLU(),N.Dropout(.3),N.Linear(64,3))
        y,x=torch.meshgrid(torch.linspace(-1,1,8),torch.linspace(-1,1,10),indexing='ij'); s.register_buffer('g',torch.stack([x.flatten(),y.flatten()],1))
    def forward(s,v): j,m=v[:,:s.n],v[:,s.n:].view(-1,512,8,10); a,b=s.f(j).chunk(2,1); h=s.k(torch.relu(s.c(m)*(1+a[:,:,None,None])+b[:,:,None,None])).flatten(2); return s.o(torch.cat([(h.softmax(2)@s.g).flatten(1),h.amax(2),j],1))
for h in 'RL':
    B=build(h); K=B['K']; X,Y=B['X'],B['Y']; F0=load('demo')[0][(load('demo')[4].h==h).to_numpy()]; pre=(K.lag<=-3).to_numpy(); tr=B['tr']&pre; te=((K.kind=='clean')&(K.src!='train')).to_numpy()&pre; a=ARM[h]; js=StandardScaler().fit(X[tr][:,a]); J=lambda x:np.clip(js.transform(x[:,a]),-4,4); fs=(F0[tr].mean((0,2,3),keepdims=True),F0[tr].std((0,2,3),keepdims=True)+1e-3); NF=lambda f,x:np.c_[J(x),((f-fs[0])/fs[1]).reshape(len(f),-1)]
    T={}; T['joints']=lambda f,x,z,d:J(x); T['map+joints']=lambda f,x,z,d:np.c_[J(x)*3,z/z0]; T['deviation+joints']=lambda f,x,z,d:np.c_[J(x)*3,d]; T['deviation only']=lambda f,x,z,d:d; z0=B['Z'][tr].std(0).mean()
    grp=pd.factorize(K.name[tr])[0]; from sklearn.model_selection import GridSearchCV,GroupKFold; from sklearn.linear_model import Ridge
    M={k:GridSearchCV(Ridge(),{'alpha':np.logspace(0,6,13)},cv=GroupKFold(5),scoring='neg_mean_squared_error').fit(t(F0[tr],X[tr],B['Z'][tr],B['D'][tr]),Y[tr],groups=grp) for k,t in T.items()}; PR={k:(lambda f,x,z,d,k=k:M[k].predict(T[k](f,x,z,d))) for k in T}
    for nm,src in (('net: joints modulate map',None),):
        nets=[fit(lambda:Film(7),NF(F0[tr],X[tr]),Y[tr]/20,steps=600,seed=s,noise=.2,wd=.05) for s in range(3)]; PR[nm]=lambda f,x,z,d:run(nets,NF(f,x))*20
    e={k:pd.Series(np.linalg.norm(p(F0[te],X[te],B['Z'][te],B['D'][te])-Y[te],axis=1)).groupby(K.name[te].to_numpy()).mean() for k,p in PR.items()}; e0=pd.Series(np.linalg.norm(Y[tr].mean(0)-Y[te],axis=1)).groupby(K.name[te].to_numpy()).mean()
    say(f'\n== {h}: unseen demos {len(e0)}, mean movement error {e0.mean():.1f} mm')
    for k in PR: say(f"  {k:26s} {e[k].mean():.1f} mm, minus mean {ci(e[k]-e0)}, minus joints {ci(e[k]-e['joints'])}")
    if h=='R':
        S=[('robot',F,Xr,Yr,Kr,(Kr.src=='regrasp').to_numpy())]
    else: S=[]
    S.append(('human',F0,X,Y,K,(K.kind=='human_regrasp').to_numpy()))
    for w,f,x,y,k_,sel in S:
        for lag in (-3,5):
            q=sel&(k_.lag==lag).to_numpy(); 
            if q.sum()<4: continue
            z=B['P'](f[q].reshape(q.sum(),-1)); d=B['dev'](z,x[q]) ; n=np.linalg.norm(y[q],axis=1); er={k:p(f[q],x[q],z,d) for k,p in PR.items()}; say(f'  {w} {q.sum()}, input at close{lag:+d}: needed {n.mean():.1f} mm, size of deviation here {np.sqrt((d**2).mean()):.2f} (demos {np.sqrt((B["D"][te]**2).mean()):.2f})')
            for k,p in er.items(): u=np.linalg.norm(p-y[q],axis=1); say(f"    {k:26s} minus no-move {ci(u-n)}, minus joints {ci(u-np.linalg.norm(er['joints']-y[q],axis=1))}, cos {np.mean((p*y[q]).sum(1)/n/np.linalg.norm(p,axis=1)):+.2f}")
(ME/'out/v3.txt').write_text('\n'.join(pr))
