from common import *
from scipy.stats import fisher_exact as F
R=pd.read_csv(OUT/'runs.csv');C=pd.read_csv(OUT/'closes.csv');rng=np.random.default_rng(1)
R['Lopen']=[C[(C.run==r)&(C.side=='L')&(C.n==1)].open.iloc[0]>0 for r in R.run]
def t(n,q,f):
    k=[int(f(q[q.model==m]).sum()) for m in('m4','m13')];N=[int((q.model==m).sum()) for m in('m4','m13')];print(n,'m4',k[0],'/',N[0],'m13',k[1],'/',N[1],'p=%.4f'%F([[k[0],N[0]-k[0]],[k[1],N[1]-k[1]]])[1])
ok=R[R.L1!='miss'];hold=lambda z:z.R1.isin(['firm','shallow'])
for c in('r2','plain',None):
    s=lambda q:q if c is None else q[q.cfg==c]
    print(c);t(' first cycle reaches release',s(R),lambda z:z.Lopen);t(' right first grasp | left holds',s(ok),hold);t(' one-hand pull',s(R),lambda z:z.dressed=='part')
print(pd.crosstab([R.pos,R.model],[R.L1!='miss',hold(R)]))
g=lambda q:np.polyfit(q.pos,q.Rproj,1)[0]*10
q=R.dropna(subset=['Rproj']);q=q[q.run!='m4bin_normal_5cm_02'];a,b=q[q.model=='m4'],q[q.model=='m13'];d=[]
for _ in range(4000):
    x,y=a.sample(len(a),replace=True,random_state=rng.integers(1<<31)),b.sample(len(b),replace=True,random_state=rng.integers(1<<31))
    if x.pos.nunique()>1 and y.pos.nunique()>1:d.append(g(y)-g(x))
print('right reach gain m4 %.2f m13 %.2f diff [%.2f, %.2f]'%(g(a),g(b),*np.percentile(d,[2.5,97.5])))
for p,z in q.groupby('pos'):print(p,z.groupby('model').Rproj.agg(['mean','std','count']).round(2).to_dict('index'))
for r in ['m13r2bin_normal_5cm_02']:
    s=load(ONLINE/f'eval_{r}').image_monotonic_s.to_numpy();i=np.diff(s).argmax();print(r,'gap at step',i,np.diff(s).max(),C[C.run==r][['side','close','open','seq']])
