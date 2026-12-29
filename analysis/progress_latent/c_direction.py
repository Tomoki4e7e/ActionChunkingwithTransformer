"""C: which inputs tell where the hand has to go (movement to the next successful close, mm)?"""
from prog import *
from sklearn.linear_model import RidgeCV; from sklearn.preprocessing import StandardScaler,FunctionTransformer; from sklearn.pipeline import make_pipeline
a,b=split(); D=[(n,S,c[1]) for n,S,c in a if c[0]]; N=train(D,ALL); F={f.stem.split('__')[1]:f for f in (A/'progress_encoder/feat').glob('demo*')}; IM={}
RI=dict(np.load(ME/'out/img_robot.npz'))
def image(n,t):
    if isinstance(n,tuple): return RI[n[0]][[0 if t[0]<n[1] else 1]].astype(np.float32)
    if n not in F: return None
    if n not in IM: z=np.load(F[n]); IM[n]=(z['t'],z['image'].astype(np.float32))
    T,I=IM[n]; return I[np.abs(T[:,None]-np.atleast_1d(t)).argmin(0)]
CLIP=lambda x:np.clip(x,-4,4)
SET={'arm joints of this hand':0,'joints+torque':1,'joints+torque+touch':2,'progress latent':3,'image':4,'image+joints+torque+touch':5,'arm joints+torque, no width':6,'arm joints of this hand+latent':7,'image+arm joints of this hand':8}
def feats(n,S,t,h):
    x=prep(S)[t]; i=image(n,t) if n else None; return [x[:,ARM[h]],x[:,:36],x,np.asarray(latent(N,x[:,ALL])),i,None if i is None else np.c_[i,x],x[:,G['arm']+G['armtq']],np.c_[x[:,ARM[h]],latent(N,x[:,ALL])],None if i is None else np.c_[i,x[:,ARM[h]]]]
P3=lambda n:torch.nn.Sequential(torch.nn.Linear(n,64),torch.nn.ReLU(),torch.nn.Dropout(.3),torch.nn.Linear(64,8),torch.nn.ReLU(),torch.nn.Linear(8,3))
pr=[]; say=lambda *s:(print(*s),pr.append(' '.join(map(str,s)))); rng=np.random.default_rng(0)
def ci(v): v=np.asarray(v,float); q=[rng.choice(v,len(v)).mean() for _ in range(3000)]; return f'{v.mean():+.1f} [{np.percentile(q,2.5):+.1f},{np.percentile(q,97.5):+.1f}]'
cols=[f'observed_{i}' for i in range(216)]; seg=pd.read_csv(A/'regrasp_from_logs/out/segments.csv'); at=pd.read_csv(A/'real_1224/regrasp/attempts.csv'); at=at[at.side=='R']
for h in sys.argv[1]:
    def rows(L):
        o=[]
        for n,S,q in L:
            c=q[h][0][0]; t=np.arange(max(c-15,0),c-2,2); 
            if image(n,t) is None: continue
            p=pos(S[:,ARM[h]],h); o.append((feats(n,S,t,h),p[c]-p[t]))
        return o
    tr=rows(D); te=rows([(n,S,c[1]) for n,S,c in b if c[0]]); Y=np.concatenate([y for _,y in tr]); base=Y.mean(0); M={}
    say(f'\n== {h}: train demos {len(tr)}, unseen {len(te)}'); e0=np.array([np.linalg.norm(base-y,axis=1).mean() for _,y in te]); say(f'  mean movement: error {e0.mean():.1f} mm')
    for k,i in SET.items():
        M[k]=make_pipeline(StandardScaler(),FunctionTransformer(CLIP),RidgeCV(np.logspace(0,6,13),cv=5)).fit(np.concatenate([f[i] for f,_ in tr]),Y); e=np.array([np.linalg.norm(M[k].predict(f[i])-y,axis=1).mean() for f,y in te]); say(f'  {k:28s} error {e.mean():.1f} mm, minus mean-movement {ci(e-e0)}')
    ix=6; sc=StandardScaler().fit(np.concatenate([f[ix] for f,_ in tr])); Z=lambda f:CLIP(sc.transform(f)); nn=[fit(lambda:P3(len(G['arm']+G['armtq'])),Z(np.concatenate([f[ix] for f,_ in tr])),Y/20,steps=1500,seed=s,noise=.3,wd=.05) for s in range(3)]
    class W: predict=staticmethod(lambda f:run(nn,Z(f))*20)
    k='net: movement latent, no width'; SET[k]=ix; M[k]=W; e=np.array([np.linalg.norm(W.predict(f[ix])-y,axis=1).mean() for f,y in te]); say(f'  {k:28s} error {e.mean():.1f} mm, minus mean-movement {ci(e-e0)}')
    pe=lambda k:np.array([np.linalg.norm(M[k].predict(f[SET[k]])-y,axis=1).mean() for f,y in te]); b0=pe('arm joints of this hand'); say('  minus arm joints of this hand:',{k:ci(pe(k)-b0) for k in SET if SET[k]})
    prs={'human':[],'robot':[]}
    for n,S,(ok,q) in a+b:
        g=q[h]
        for u,v in zip(g[:-1],g[1:]):
            if u[2]=='empty' and v[2]=='grasp': prs['human'].append((n,S,u[0],v[0]))
    if h=='R':
        for r in seg.itertuples():
            g=at[(at.run==r.run)&(at.close<r.close)&(at.label=='empty')].sort_values('close')
            if len(g): prs['robot'].append(((r.run,int(g.close.iloc[-1])),pd.read_csv(R/'output/online'/r.run/'inference.csv',usecols=cols)[cols].to_numpy(),int(g.close.iloc[-1]),int(r.close)))
    for w,L in prs.items():
        if len(L)<4: say(f'  {w}: {len(L)} pairs, skipped'); continue
        for lag in (-3,5):
            fy=[]
            for n,S,c,s in L: p=pos(S[:,ARM[h]],h); fy.append((feats(n,S,np.array([c+lag]),h),p[s]-p[c+lag]))
            y=np.array([v for _,v in fy]); loo=(y.sum(0)-y)/(len(y)-1); z=np.linalg.norm(y,axis=1); say(f'  {w} pairs {len(L)}, input at close{lag:+d}: needed movement {z.mean():.1f} mm (mean xyz {y.mean(0).round(1)}), error of own mean movement {np.linalg.norm(y-loo,axis=1).mean():.1f}')
            for k,i in SET.items():
                if any(f[i] is None for f,_ in fy): continue
                P_=np.concatenate([M[k].predict(f[i]) for f,_ in fy]); cs=(P_*y).sum(1)/np.linalg.norm(P_,axis=1)/z; say(f'    {k:28s} error minus no-move {ci(np.linalg.norm(P_-y,axis=1)-z)}, minus own mean {ci(np.linalg.norm(P_-y,axis=1)-np.linalg.norm(y-loo,axis=1))}, cos {np.mean(cs):+.2f}, r(x,y,z) {[round(np.corrcoef(P_[:,j],y[:,j])[0,1],2) for j in range(3)]}')
(ME/f'out/c_{sys.argv[1]}.txt').write_text('\n'.join(pr))
