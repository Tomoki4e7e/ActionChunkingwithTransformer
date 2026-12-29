"""E: contact size on real misses, and 'contact expected at this progress - measured' (progress from joints only) as the disagreement"""
from prog import *
a,_=split(); D=[(n,S,c[1]) for n,S,c in a if c[0]]; pr=[]; say=lambda *s:(print(*s),pr.append(' '.join(map(str,s)))); rng=np.random.default_rng(0)
r=lambda x:np.sqrt((x[:,TC['R']]**2).mean(-1)); X=np.concatenate([prep(S) for _,S,_ in D]); Y=np.concatenate([label(S,q) for _,S,q in D])[:,None]*3; size=r(X)[:,None]; SET={'arm+width':G['arm']+G['width'],'arm only':G['arm']}; N={k:[fit(lambda:P(len(c)),X[:,c],Y,seed=s,loss='l1') for s in range(3)] for k,c in SET.items()}; E={}
for k,c in SET.items():
    p=run(N[k],X[:,c]); l=latent(N[k],X[:,c]); m,s=l.mean(0),l.std(0)+1e-3; E[k]=(m,s,[fit(lambda:mlp(1,1,32),p,size,seed=0,noise=.02,steps=2000)],[fit(lambda:mlp(l.shape[1],1,64),(l-m)/s,size,seed=0,steps=2000)])
def sig(x):
    o={'constant (measured only)':-r(x)}
    for k,c in SET.items(): p=run(N[k],x[:,c]); m,s,e1,e2=E[k]; o[f'expected from progress value, {k}']=run(e1,p)[:,0]-r(x); o[f'expected from progress latent, {k}']=run(e2,(latent(N[k],x[:,c])-m)/s)[:,0]-r(x)
    return o
cl=pd.read_csv(A/'plan_touch_gap/out/closes.csv'); cl=cl[(cl.n==1)&cl.miss.notna()&cl.grp.isin(['trial','other'])&(cl.h=='R')]; cols=[f'observed_{i}' for i in range(216)]
V={t:sig(prep(pd.read_csv(R/'output/online'/t.split('__')[1]/'inference.csv',usecols=cols)[cols].to_numpy())) for t in cl.tag.unique()}
for g,q in cl.groupby('grp'):
    m=q.miss.to_numpy(); say(f'\n{g}: miss {(m==1).sum()}, firm {(m==0).sum()}')
    for k in next(iter(V.values())):
        win=[V[t.tag][k][t.close+3:min(t.close+10,t.end)] for t in q.itertuples()]; pre=[V[t.tag][k][max(t.close-10,0):t.close] for t in q.itertuples()]; w=np.array([x.mean() if len(x) else np.nan for x in win]); pm=np.array([x.mean() for x in pre])
        z=lambda i:(auc(w[i][m[i]==1],w[i][m[i]==0]),auc(np.concatenate([win[j] for j in i if m[j]==1]+[[]]),np.concatenate([pre[j] for j in i]))); p=z(np.arange(len(q))); bb=np.nanpercentile([z(rng.integers(0,len(q),len(q))) for _ in range(300)],[2.5,97.5],0)
        say(f'  {k:46s} median before {np.median(pm):+.2f} miss {np.nanmedian(w[m==1]):+.2f} firm {np.nanmedian(w[m==0]):+.2f} | miss v firm {p[0]:.2f} [{bb[0][0]:.2f},{bb[1][0]:.2f}], miss v before close {p[1]:.2f} [{bb[0][1]:.2f},{bb[1][1]:.2f}]')
(ME/'out/e.txt').write_text('\n'.join(pr))
