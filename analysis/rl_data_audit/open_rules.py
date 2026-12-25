"""Opening rules without RL on ④'s regenerated plans (definitions: README 'Opening rules without RL'). Open loop on recorded frames.
-> out/open_rules_closes.csv (first decision step of every rule per close), out/open_rules_summary.csv, printed tables. `python open_rules.py [partial]`"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import sys; from pathlib import Path
import numpy as np,pandas as pd
ME=Path(__file__).resolve().parent; R=ME.parents[1]; OUT=ME/'out'; sys.path[:0]=[str(ME),str(R/'src'),str(R/'analysis/miss_regrasp_eval')]
import rollout as ro; from reach_set_eval import contact_label
PARTIAL='partial' in sys.argv; W={'L':7,'R':16}; TAC={'L':slice(126,216),'R':slice(36,126)}; PAT=np.load(R/'log/tactile_empty_pattern/both.npz'); KEY={'L':'left','R':'right'}
TH=[.3,.4,.5,.6,.7,.8,.9,1.]; MS=[3,5,8,12]; D=[f'd{a:g}_{m}' for a in TH for m in MS]; RULES=['a','b','c']+D; K=50; NONE=10**6
def decide(P,S,s,c,stop):
    """first step t in [c+3, stop) at which each rule says open; NONE if never"""
    w=W[s]; T=len(P); has=np.isfinite(P[:,0,0]); V=P[:,:,w]; f={r:NONE for r in RULES}
    pol=ro.make_policy(1.,10); t0=max(0,c-49)
    if not has[t0:stop].all(): return None
    for t in range(t0,stop):
        b=ro.step(pol,P[t],S[t])[w]
        if t<c+3: continue
        a=np.arange(min(K,t+1)); a=a[has[t-a]]; v=V[t-a,a]
        x=np.exp(-.01*np.arange(len(v)))[::-1]
        if f['a']==NONE and x@v/x.sum()>.035: f['a']=t
        if f['b']==NONE and b>.035: f['b']=t
        if f['c']==NONE and v[0]>.035: f['c']=t
        u=v[a<=t-c-3]; n=len(u); h=(u>.035).mean()
        for q in TH:
            for m in MS:
                if f[f'd{q:g}_{m}']==NONE and n>=m and h>=q-1e-9: f[f'd{q:g}_{m}']=t
    return f
def share(P,s,c,op):
    x=[]
    for k in range(5,21):
        t=c+k
        if t>=op or t>=len(P): break
        a=np.arange(k); x.append((P[t-a,a,W[s]]>.035).mean())
    return np.mean(x) if x else np.nan
def full(t,p,T): P=np.full((T,K,18),np.nan,np.float32); P[t]=p; return P
lab=pd.read_csv(OUT/'labels.csv',low_memory=False).set_index('run'); c=pd.read_csv(OUT/'closes_all.csv')
c.loc[(c.run=='eval_m13bin_normal_5cm_02')&(c.side=='R')&(c.n==1),'label']='grasp'
e=pd.read_csv(R/'analysis/slip_diagnosis/events.csv'); e=e[e.src=='real']; E={}
for x in e.itertuples(): E.setdefault((x.run if x.run.startswith('eval_') else 'eval_'+x.run,x.side),[]).append(int(x.onset))
runs=lab.index[lab.j6&(lab.binary==True)]; rows=[]; miss=[]
for r in runs:
    F=[p for p in (ME/f'cache/real__{r}.npz' if r.startswith('eval_m4') else ME/f'cache_holds/{r}.npz',) if p.is_file()]
    k=c[(c.run==r)&c.label.isin(['empty','none','grasp'])]
    if not len(k): continue
    if not F: miss.append(r); continue
    z=np.load(F[0]); T=int(k['T'].iloc[0]); P=full(z['t'],z['p'],T); S=pd.read_csv(R/f'output/online/{r}/inference.csv',usecols=[f'observed_{i}' for i in range(18)])[[f'observed_{i}' for i in range(18)]].to_numpy()
    for q in k.itertuples():
        op=q.open if q.open>0 else NONE; sl=min([o for o in E.get((r,q.side),[]) if q.close<o<min(op,T)] or [NONE]); firm=q.label=='grasp'; H=min(op,sl,T) if firm else NONE
        stop=min(T,(op+10 if firm and H==op else H if firm else min(op,T)))
        f=decide(P,S,q.side,q.close,stop)
        if f is None: miss.append((r,q.side,q.n)); continue
        rows.append(dict(run=r,side=q.side,n=q.n,label='firm' if firm else 'miss',staged=bool(lab.staged[r]),date=lab.date[r],src='m4' if 'eval_m4' in r else 'm13' if 'eval_m13' in r else 'off16k' if 'off16k' in r else 'ss16k',close=q.close,open=op,H=H,end='open' if H==op else 'slip' if H==sl else 'record',T=T,share=share(P,q.side,q.close,min(op,T)),**f))
for g in sorted((ME/'cache').glob('demo_*.npz')):
    z=np.load(g); S=z['S'].astype(float); T=len(S); P=full(z['t'],z['p'],T)
    for s in 'LR':
        x=S[:,W[s]]<.025; C=S[:,TAC[s]]-S[:5,TAC[s]].mean(0)
        t=1;n=0
        while t<T:
            if x[t] and not x[t-1]:
                o=np.flatnonzero(S[t:,W[s]]>.035); op=t+int(o[0]) if len(o) else NONE; u=min(op,T); a,b=min(t+8,u-1),min(t+23,u); l_=contact_label(C[a:max(b,a+1)].mean(0),PAT[KEY[s]+'_u']); n+=1
                if l_ in('grasp','empty','none'):
                    firm=l_=='grasp'; H=u if firm else NONE; f=decide(P,S[:,:18],s,t,min(T,op+10 if firm and op<NONE else u))
                    if f: rows.append(dict(run=g.stem,side=s,n=n,label='firm' if firm else 'miss',staged=False,date='demo',src='demo',close=t,open=op,H=H,end='open' if op<NONE else 'record',T=T,share=share(P,s,t,u),**f))
                    else: miss.append((g.stem,s,n))
                t=u
            t+=1
d=pd.DataFrame(rows); d.to_csv(OUT/'open_rules_closes.csv',index=False,float_format='%.4g'); print('closes',len(d),'runs',d.run.nunique(),'| without plans:',len(miss),miss[:12])
