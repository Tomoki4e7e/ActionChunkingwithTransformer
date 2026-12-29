"""A: how much of the 'expected touch' signal comes from the gripper widths"""
from common import *
tr=[S for _,S in demos('train') if clean(S)[0]]; print(len(tr),'clean train demos'); X=np.concatenate([prep(S) for S in tr])
SET={'all':G['arm']+G['width']+G['armtq']+G['griptq'],'joints':G['arm']+G['width'],'no width':G['arm']+G['armtq']+G['griptq'],'no width, no grip torque':G['arm']+G['armtq'],'arm joints':G['arm'],'arm torque':G['armtq'],'width only':G['width'],'grip torque only':G['griptq'],'constant':None}
NET={k:[fit(lambda:mlp(len(c),180),X[:,c],X[:,36:],seed=s) for s in range(3)] for k,c in SET.items() if c}
c=pd.read_csv(A/'plan_touch_gap/out/closes.csv'); c=c[(c.n==1)&c.miss.notna()&c.grp.isin(['trial','other'])]; cols=[f'observed_{i}' for i in range(216)]; V={}
r=lambda y:np.sqrt((y**2).mean(-1))
for t in c.tag.unique():
    x=prep(pd.read_csv(R/'output/online'/t.split('__')[1]/'inference.csv',usecols=cols)[cols].to_numpy())
    for k,q in SET.items():
        P=run(NET[k],x[:,q]) if q else np.zeros((len(x),180))
        for h in 'LR': j=TC[h]; V[t,h,k]=r(P[:,j.start-36:j.stop-36])-r(x[:,j])
O=[]; rng=np.random.default_rng(0)
for h in 'RL':
    for g in ('trial','other'):
        q=c[(c.grp==g)&(c.h==h)]; m=q.miss.to_numpy()
        if not (m==1).any(): continue
        for k in SET:
            win=[V[a.tag,h,k][a.close+3:min(a.close+10,a.end)] for a in q.itertuples()]; pre=[V[a.tag,h,k][max(a.close-10,0):a.close] for a in q.itertuples()]; w=np.array([x.mean() if len(x) else np.nan for x in win])
            f=lambda i:(auc(w[i][m[i]==1],w[i][m[i]==0]),auc(np.concatenate([win[j] for j in i if m[j]==1]+[[]]),np.concatenate([pre[j] for j in i]))); a=f(np.arange(len(q))); b=np.array([f(rng.integers(0,len(q),len(q))) for _ in range(200)]); lo,hi=np.nanpercentile(b,[2.5,97.5],0)
            O.append(dict(hand=h,grp=g,miss=int((m==1).sum()),firm=int((m==0).sum()),inputs=k,v_firm=a[0],v_firm_lo=lo[0],v_before=a[1],lo=lo[1],hi=hi[1]))
o=pd.DataFrame(O); o.to_csv(ME/'out/a.csv',index=False); print(o.round(2).to_string())
