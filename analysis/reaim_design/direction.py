"""D: can anything recorded at a miss tell where the next, firm grasp was? -> out/direction.csv/.txt"""
from common import *
import torch; torch.set_num_threads(4)
sys.path.insert(0,str(R/'analysis/regrasp_attention')); from opening import opening
from regrasp_reach_eval import Planner
from diagnose import closes
P=Planner(CK,'cuda'); D0=pd.read_csv(AUD/'distance.csv'); ID={s:D0[(D0.label=='grasp')&~D0.staged&(D0.side==s)][['ox','oy']].median().values for s in 'LR'}; L=[]
def pr(x): print(x); L.append(str(x))
def feat(im):
    with torch.inference_mode():
        x=torch.from_numpy(np.ascontiguousarray(im)).permute(2,0,1).float().div(255).cuda()[None,None]; n=P.model
        while not hasattr(n,'backbones'): n=n.model
        f=n.backbones[0](P.model.image_input(x)[:,0])[0][0]; return torch.cat([f.mean((2,3)),f.amax((2,3))],1)[0].float().cpu().numpy()
rows=[];T=[];Fe=[]
def add(S,img,s,k,op,k2,meta):
    im=np.ascontiguousarray(img(max(k-5,0))); o=opening(cv2.cvtColor(im,cv2.COLOR_RGB2BGR)); e=np.full(2,np.nan) if o is None else np.array(o[:2] if s=='L' else o[2:]); h=px(s,S[k]); h2=px(s,S[k2]); w0,w1=min(k+4,op-1),min(k+23,op)
    dq=S[k2,ARM[s]].astype(float)-S[k,ARM[s]]; m=h2-h; res=dq-K[s]@m; rows.append(dict(meta,side=s,k=k,k2=k2,dx=m[0],dy=m[1],size=np.hypot(*m),deg=np.rad2deg(np.sqrt((dq**2).mean())),hidden=np.linalg.norm(res)/max(np.linalg.norm(dq),1e-9),offx=h[0]-e[0]-ID[s][0],offy=h[1]-e[1]-ID[s][1],wait=k2-op,**{f'q{i}':v for i,v in enumerate(S[k,ARM[s]])}))
    T.append(S[w0:max(w1,w0+1),TAC[s]].astype(float).mean(0)-S[max(k-8,0):max(k-3,1),TAC[s]].mean(0)); Fe.append(feat(im))
l=pd.read_csv(AUD/'labels.csv'); c=pd.read_csv(AUD/'closes_all.csv').merge(l[['run','staged','j6','binary']],on='run'); c=c[c.j6&~c.staged].sort_values(['run','side','n'])
for (r,s),g in c.groupby(['run','side']):
    g=g.reset_index(drop=True); q=[(a,b) for a,b in zip(g.itertuples(),g.iloc[1:].itertuples()) if a.label in ('empty','none') and a.open>0 and b.label in ('grasp','empty','none')]
    if not q: continue
    S=real_state(r); im=lambda t:cv2.cvtColor(real_img(r,t),cv2.COLOR_BGR2RGB)
    for a,b in q: add(S,im,s,a.close,a.open,b.close,dict(run=r,src='robot',ok=b.label=='grasp',n=a.n))
for sp in ('test','eval'):
    for e in episodes(sp):
        for s in 'LR':
            q=closes(e['S'].astype(float),s)
            for i,a in enumerate(q):
                if a[2]=='grasp': continue
                b=next((x for x in q[i+1:] if x[2]=='grasp'),None)
                if b: add(e['S'],e['img'],s,a[0],a[1],b[0],dict(run=e['name'],src='human',ok=True,n=i+1))
d=pd.DataFrame(rows); T=np.array(T); Fe=np.array(Fe); d.to_csv(OUT/'direction.csv',index=False,float_format='%.4g')
pr(f'pairs robot firm {((d.src=="robot")&d.ok).sum()} ({d[(d.src=="robot")&d.ok].run.nunique()} runs), robot empty again {((d.src=="robot")&~d.ok).sum()}, human {(d.src=="human").sum()} ({d[d.src=="human"].run.nunique()} demos)')
pr(d.groupby(['src','ok','side'])[['dx','dy','size','deg','hidden','wait']].median().round(2).to_string())
def ridge(X,Y,run,side,k=6,lam=5.):
    """leave one run out, PCA inside the fold, per-hand mean removed inside the fold"""
    p=np.zeros_like(Y); mm=np.zeros_like(Y)
    for r in np.unique(run):
        te=run==r; tr=~te; Xs=np.zeros_like(X); mu={}
        for s in 'LR':
            a=tr&(side==s); b=side==s; mu[s]=Y[a].mean(0); Xs[b]=X[b]-X[a].mean(0)
        sd=Xs[tr].std(0)+1e-9; Z=Xs/sd
        if Z.shape[1]>k: Z=Z@np.linalg.svd(Z[tr],full_matrices=False)[2][:k].T; Z=Z/(Z[tr].std(0)+1e-9)
        Yc=Y-np.array([mu[s] for s in side]); w=np.linalg.solve(Z[tr].T@Z[tr]+lam*np.eye(Z.shape[1]),Z[tr].T@Yc[tr]); mm[te]=Y[te]-Yc[te]; p[te]=mm[te]+Z[te]@w
    return p,mm
cs=lambda a,b:np.mean((a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-9)); mse=lambda a,b:np.sqrt(((a-b)**2).sum(1).mean())
for name,sel in (('robot firm',(d.src=='robot')&d.ok),('human',d.src=='human'),('pooled',d.ok)):
    sel=sel.values&d.offx.notna().values; g=d[sel]; run=g.run.values; side=g.side.values; Q=g[[f'q{i}' for i in range(7)]].values; O=g[['offx','offy']].values
    for tn,Y in (('image move px',g[['dx','dy']].values),):
        pr(f'-- {name}, n {len(g)}, runs {g.run.nunique()}, by hand {g.side.value_counts().to_dict()}: {tn}; error no move {mse(Y,0*Y):.1f}')
        Yc=Y-np.array([Y[side==s].mean(0) for s in side]); pr(f'   mean move by hand {({s:Y[side==s].mean(0).round(1).tolist() for s in "LR"})}')
        for fn,X in (('offset',O),('touch',T[sel]),('joints',Q),('image feat',Fe[sel]),('all',np.c_[O/O.std(0),(T[sel]/(T[sel].std(0)+1e-9))/9.5,Q/Q.std(0)/2.6,(Fe[sel]/(Fe[sel].std(0)+1e-9))/32])):
            p,m=ridge(X,Y,run,side); s0=cs(p-m,Y-m); r=np.random.default_rng(0); nu=[]
            for _ in range(1000):
                i=np.arange(len(g))
                for s in 'LR': a=np.flatnonzero(side==s); i[a]=r.permutation(a)
                p2,m2=ridge(X,Y[i],run,side); nu.append(cs(p2-m2,Y[i]-m2))
            pr(f'   {fn:10s} cos {cs(p,Y):+.2f} (mean move only {cs(m,Y):+.2f}); beyond the mean {s0:+.2f}, permutation p {np.mean(np.array(nu)>=s0):.3f}; error {mse(p,Y):.1f} vs mean move {mse(m,Y):.1f} px')
from sklearn.metrics import roc_auc_score as auc
q=d[d.src=='robot'].copy(); sg=q.side.map({'L':1,'R':-1}); q['inward']=q.dx*sg; q['toward']=np.hypot(q.offx,q.offy)-np.hypot(q.offx+q.dx,q.offy+q.dy)
pr('-- natural robot misses: next close firm vs empty again')
for s in ('L','R','LR'):
    for nn,g in (('all',q[q.side.isin(list(s))]),('n=1',q[q.side.isin(list(s))&(q.n==1)])):
        if g.ok.nunique()<2: continue
        o=[]
        for v in ('size','deg','hidden','inward','dy','toward','wait'):
            z=g[g[v].notna()]; G=[x for _,x in z.groupby('run')]; r=np.random.default_rng(0); b=[]
            for _ in range(500):
                x=pd.concat([G[i] for i in r.integers(0,len(G),len(G))]); b+=[auc(x.ok,x[v])] if x.ok.nunique()>1 else []
            o.append(f'{v} {auc(z.ok,z[v]):.2f} [{np.percentile(b,2.5):.2f},{np.percentile(b,97.5):.2f}]')
        pr(f'   {s} {nn}: firm {g.ok.sum()} empty {(~g.ok).sum()} runs {g.run.nunique()} | AUC '+', '.join(o))
pr('-- share of first misses with a clearly large image offset')
D0['miss']=D0.label.isin(['empty','none'])
for st in (False,True):
    for s in 'LR':
        f=D0[(D0.side==s)&(D0.label=='grasp')&~D0.staged].err.dropna(); m=D0[(D0.side==s)&D0.miss&(D0.staged==st)].err; k=m.dropna(); pr(f'   {"staged" if st else "natural"} {s}: limit {f.quantile(.95):.1f} px, {(k>f.quantile(.95)).sum()}/{len(k)} (no opening found {m.isna().sum()}), median {k.median():.1f} vs firm {f.median():.1f}')
(OUT/'direction.txt').write_text('\n'.join(L))
