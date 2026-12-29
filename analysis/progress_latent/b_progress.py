"""B: does a progress target make the network use joints beyond the arm pose, torque and touch?"""
from prog import *
a,b=split(); D=[(n,S,c[1]) for n,S,c in a if c[0]]; H=[(n,S,c[1]) for n,S,c in b if c[0]]; print(len(D),len(H))
X=np.concatenate([prep(S) for _,S,_ in H]); Y=np.concatenate([label(S,q) for _,S,q in H]); ep=np.concatenate([np.full(len(S),i) for i,(_,S,_) in enumerate(H)]); err=lambda p:np.array([np.abs(p-Y)[ep==i].mean() for i in range(len(H))])*100
SET={'all':ALL,'joints (arm+width)':G['arm']+G['width'],'arm joints only':G['arm'],'no width':G['arm']+G['armtq']+G['griptq']+G['touch'],'no arm joints':G['width']+G['armtq']+G['griptq']+G['touch'],'torque only':G['armtq']+G['griptq'],'touch only':G['touch']}
rng=np.random.default_rng(0); O=[]
for k,c in SET.items():
    N=train(D,c); e=err(run(N,X[:,c])[:,0]/3); O.append((k,e.mean(),e.std()/len(e)**.5))
    if k=='all': N0=N; e0=e
for g,c in G.items():
    v=[]
    for _ in range(5): Z=X.copy(); Z[:,c]=X[rng.permutation(len(X))][:,c]; v.append(err(run(N0,Z)[:,0]/3))
    v=np.mean(v,0); O.append(('shuffle '+g,v.mean(),v.std()/len(v)**.5))
o=pd.DataFrame(O,columns=['inputs','error_pct','se']); o['vs_all']=o.error_pct/e0.mean()-1; o.to_csv(ME/'out/b.csv',index=False); print(o.round(2).to_string())
c=pd.read_csv(A/'plan_touch_gap/out/closes.csv'); c=c[(c.n==1)&c.miss.notna()&(c.grp=='trial')&(c.h=='R')]; cols=[f'observed_{i}' for i in range(216)]; W=[]
for t in c.itertuples():
    p=run(N0,prep(pd.read_csv(R/'output/online'/t.tag.split('__')[1]/'inference.csv',usecols=cols)[cols].to_numpy()))[:,0]/3; z=lambda k:p[t.close+k] if t.close+k<len(p) else np.nan; W.append((t.miss,z(-5),z(5),z(15),z(30)))
w=pd.DataFrame(W,columns=['miss','before 5','after 5','after 15','after 30']); print('real right first close, median progress\n',w.groupby('miss').median().round(3)); w.to_csv(ME/'out/b_real.csv',index=False); print('AUC miss lower than firm, after 5/15/30:',[round(auc(-w[w.miss==1][k],-w[w.miss==0][k]),2) for k in ('after 5','after 15','after 30')])
