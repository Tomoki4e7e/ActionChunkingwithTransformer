"""Check: touch BEFORE the fingers start to move (last 4 steps with width > 47 mm, state is a causal filter) instead of the 4 steps before width < 25 mm. -> pre2.txt"""
import sys; from table import *; L=[]
def pr(*a): print(*a); L.append(' '.join(map(str,a)))
d=pd.read_csv('right.csv',low_memory=False); C={}
def st(r):
    if r.run not in C:
        C.clear(); C[r.run]=pd.read_csv(R/'output/online'/r.run/'inference.csv',usecols=[f'observed_{i}' for i in range(216)])[[f'observed_{i}' for i in range(216)]].to_numpy()
    return C[r.run]
v=[]; gap=[]; q=d[d.s!='demo'].sort_values(['run','n']).copy()
for r in q.itertuples():
    S=st(r); t=r.close; k=t-1
    while k>0 and t-k<40 and S[k,16]<=.047: k-=1
    T=S[:,TAC['R']]-S[:5,TAC['R']].mean(0); v.append(np.linalg.norm(T[max(k-3,0):k+1].mean(0)) if S[k,16]>.047 else np.nan); gap.append(t-k)
q['pre2']=v; q['gap']=gap; pr('steps from first finger motion to < 25 mm, median',q.groupby('s').gap.median().to_dict())
def auc(x,y): z=x[:,None]-y; return (z>0).mean()+.5*(z==0).mean()
F=q[(q.n==1)&(q.miss|q.hold)]
for s in ('1224','old'):
    a=F[F.s==s]; x,y=a[a.miss].pre2.dropna().to_numpy(),a[a.hold].pre2.dropna().to_numpy(); rng=np.random.default_rng(0); b=[1-auc(rng.choice(x,len(x)),rng.choice(y,len(y))) for _ in range(1000)]; pr(s,'first closes AUC (hold has more touch before)',round(1-auc(x,y),2),np.percentile(b,[2.5,97.5]).round(2),'median miss/hold',round(np.median(x)),round(np.median(y)))
    B=pd.read_csv('B1.csv' if s=='1224' else 'B2.csv')[['run','n','hold']].merge(q[['run','n','pre2']],on=['run','n']); u=B[B.hold].pre2.dropna().to_numpy(); w=B[~B.hold].groupby('run').pre2.median().dropna().to_numpy(); b=[auc(rng.choice(u,len(u)),rng.choice(w,len(w))) for _ in range(1000)]; pr(s,'re-closes: hold vs per-run median of failed AUC',round(auc(u,w),2),np.percentile(b,[2.5,97.5]).round(2),'medians',round(np.median(u)),round(np.median(w)))
    for T in (300,600,1000): lo=B.pre2<T; pr(f'   pre2<{T}: {B[lo].hold.sum()}/{lo.sum()} held, above {B[~lo].hold.sum()}/{(~lo).sum()}')
Path('pre2.txt').write_text('\n'.join(L))
