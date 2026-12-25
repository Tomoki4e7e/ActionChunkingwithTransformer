"""Exact split of the MOVEMENT of the right-arm command along the leg, step by step: dc = sum wbar*dx (plans moving on along their own path) + sum dw*(xbar-cbar) (plans entering, leaving or fading).
By phase in which the plan was made and by age. Also: how the newest plans' own next close follows the hand. -> out/motion.txt, out/motion.csv"""
from common import *
RU=runs(); PH=['approach (before 1st close)','closed empty','open after miss']; rows=[]; fol=[]
for r,i in RU.items():
    z=np.load(ME/f'out/{r}.npz'); C,W,S=z['C'],z['W'].astype(float),z['S']; W/=W.sum(1,keepdims=True); T=len(S); m=pos(S[:,RA])[:,0]; X=pos(C[...,RA])[...,0]; q=i['closes']; m0=m[i['t0']]; made=np.full(T,2); made[:i['t0']]=0
    for a,b,_ in q: made[a:min(b,T)]=1
    for n in range(len(q)-1):
        for name,a,b in (('closed',q[n][0],q[n][1]),('open',q[n][1],q[n+1][0])):
            acc=dict(run=r,group=i['group'],n=n+1,phase=name,hand=m[b]-m[a]); prog=np.zeros(3); turn=np.zeros(3); page=np.zeros(5); ent=0; tot=0
            for t in range(a,b):       # command t -> t+1
                w0,w1=np.zeros(51),np.zeros(51); w0[1:]=W[t]; w1[:50]=W[t+1]          # index = age at t+1
                g=np.flatnonzero((w0>0)|(w1>0)); g=g[t+1-g>=0]; mk=made[t+1-g]; x1=np.array([X[t+1-k,k] if k<50 else np.nan for k in g]); x0=np.array([X[t+1-k,k-1] if k>0 else np.nan for k in g]); a0,a1=w0[g],w1[g]
                x1=np.where(np.isnan(x1),x0,x1); x0=np.where(np.isnan(x0),x1,x0); c0,c1=a0@x0,a1@x1; ref=(c0+c1)/2; P=(a0+a1)/2*(x1-x0); Q=(a1-a0)*((x0+x1)/2-ref); tot+=c1-c0; assert abs(P.sum()+Q.sum()-(c1-c0))<1e-6
                for k in range(3): prog[k]+=P[mk==k].sum(); turn[k]+=Q[mk==k].sum()
                for j in range(5): page[j]+=P[(g//10)==j].sum()
                ent+=Q[g==0].sum()
            acc.update(cmd=tot,enter=ent,**{f'prog{k}':prog[k] for k in range(3)},**{f'turn{k}':turn[k] for k in range(3)},**{f'age{j}':page[j] for j in range(5)}); rows.append(acc)
    for t in range(i['t0']+1,i['t1']):
        j=np.flatnonzero(C[t,:,16]<.025); 
        if made[t]==2 and len(j): fol.append(dict(run=r,group=i['group'],hand=m[t]-m0,plan=X[t,j[0]]-m0,t=t))
d=pd.DataFrame(rows); d.to_csv(ME/'out/motion.csv',index=False,float_format='%.4g'); f=pd.DataFrame(fol); o=[]
for G in ('failed','regrasped'):
    for nm,h in (('first cycle',d[(d.n==1)]),('later cycles',d[d.n>1])):
        for p in ('closed','open'):
            x=h[(h.group==G)&(h.phase==p)].groupby('run').mean(numeric_only=True); 
            if not len(x): continue
            o.append(f'{G}, {nm}, gripper {p} (runs {len(x)}): hand {ci(x.hand)}, command {ci(x.cmd)} mm = plans following their own path '+'; '.join(f'{PH[k]} {ci(x[f"prog{k}"])}' for k in range(3))+' | plans entering/leaving/fading '+'; '.join(f'{PH[k]} {ci(x[f"turn{k}"])}' for k in range(3))+f' (newest entering {ci(x.enter)}) | own path by age 0-9..40-49: '+', '.join(f'{x[f"age{j}"].mean():+.1f}' for j in range(5)))
sl=[]
for r,g in f.groupby('run'):
    if g.hand.std()>3: sl.append((g.group.iloc[0],np.polyfit(g.hand,g.plan,1)[0],g.t.max()))
sl=pd.DataFrame(sl,columns=['g','s','t']); o.append('newest plans while open: planned close position against the current hand position, slope within a run: '+'; '.join(f'{k} {ci(g.s)} n={len(g)}' for k,g in sl.groupby('g')))
# between runs, at the first re-close
t='\n'.join(o); print(t); (ME/'out/motion.txt').write_text(t+'\n')
