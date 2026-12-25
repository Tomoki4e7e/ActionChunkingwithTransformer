"""Task 3, design in README 'Touch history as an input of a selector'. -> out/touch_history2.csv, out/touch_history2_scores.csv"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import sys; from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
ME=Path(__file__).resolve().parent; R=ME.parents[1]; sys.path[:0]=[str(R/'analysis/real_m4_m13_1223'),str(R/'src')]
from labels import L
from tactile_empty_pattern import EmptyPattern
EP=EmptyPattern(R/'log/tactile_empty_pattern/both.npz'); W={'L':7,'R':16}; TAC={'L':slice(126,216),'R':slice(36,126)}
l=pd.read_csv(ME/'out/labels.csv',low_memory=False); v=pd.read_csv(ME/'out/labels_v2.csv').merge(l[['run','binary','date']]); v=v[(v.binary.astype(str)=='True')&(v.confidence=='high')]; date=l.set_index('run').date
c=pd.read_csv(ME/'out/closes_all.csv'); c1=c[c.n==1].set_index(['run','side']); ncl=c.groupby(['run','side']).size(); H={}
for x in L.itertuples():
    for s,q in (('L',x.L1),('R',x.R1)):
        if not x.uncertain and q in('firm','miss'): H['eval_'+x.run,s]=(int(q=='miss'),'main')
for x in v[v.source!='image_judged_1223'].itertuples():
    for s in 'LR':
        held={'dressed':1,'both_held':1,'left_only':int(s=='L'),'right_only':int(s=='R'),'fail':0}.get(x.outcome)
        if (x.run,s) not in c1.index or held is None or (held and ncl[x.run,s]>1 and c1.loc[(x.run,s)].held<100): continue
        H[x.run,s]=(1-held,'main' if x.source=='human' else 'new')
cols=[f'observed_{i}' for i in range(216)]; cache={}
def states(r):
    if r not in cache: S=pd.read_csv(R/f'output/online/{r}/inference.csv',usecols=cols)[cols].to_numpy(); cache[r]=(np.concatenate([S[:,:36],S[:,36:]],1),EP.apply(S))
    return cache[r]
def plans(r):
    f=ME/f'cache/real__{r}.npz' if r.startswith('eval_m4') else ME/f'cache_holds/{r}.npz'
    if not f.is_file(): return None
    z=np.load(f); return dict(zip(z['t'].tolist(),z['p']))
rows=[]; PL={}
for (r,s),(y,st) in H.items():
    if (r,s) not in c1.index: continue
    q=c1.loc[(r,s)]; raw,S=states(r); i=int(q.close)
    if r not in PL: PL[r]=plans(r)
    rows.append(dict(run=r,side=s,y=y,set=st,date=date[r],close=i,held=int(q.held),T=len(S),touch=q.label))
d=pd.DataFrame(rows); print('closes',len(d),d.groupby(['set','side','y']).size().unstack().to_dict('index')); print('touch label vs picture/human label'); print(pd.crosstab([d.set,d.touch],d.y))
def lag(a,i): return a[max(i,0)]
def build(e,k,pat=True):
    """dict input -> (n, frames, 90) or (n, m) arrays"""
    N,D,hist,wd,sh=[],[],[],[],[]
    for x in e.itertuples():
        S=states(x.run)[int(pat)]; a=S[:,TAC[x.side]]; b=a[max(x.close-8,0):max(x.close-2,1)].mean(0); t=x.close+k; w=W[x.side]
        N.append(a[t]-a[:5].mean(0)); hist.append(np.stack([lag(a,j)-b for j in range(t-19,t+1)])); wd.append([S[t,w],S[t,18+w]]); p=PL[x.run]; ts=[u for u in range(x.close+1,t+1)]
        sh.append(np.mean([p[u][t-u,w]>.035 for u in ts]) if p and all(u in p for u in ts) else np.nan)
    return np.array(N)/1e4,np.array(hist)/1e4,np.array(wd),np.array(sh)
def feat(A,pc): return np.concatenate([np.log(np.linalg.norm(A,axis=-1,keepdims=True)+.02),pc.transform(A.reshape(-1,90)).reshape(*A.shape[:-1],-1)],-1)
def summ(F): return np.concatenate([F[:,-1],F.mean(1),F.max(1),F.min(1),F[:,-1]-F[:,0]],1)
IN=['1 now','2 now-pre','3a hist 1s','3b hist 2s','4 episode time','5 width+effort','3b+5','3b MLP','6 share of plans']
def scores(e,k,split,pat=True):
    N,Hi,wd,sh=build(e,k,pat); y=e.y.values; P={n:np.full(len(e),np.nan) for n in IN}; P['6 share of plans']=sh
    g=e.run.values if split=='run' else e.date.values; u=np.unique(g); fold=dict(zip(u[np.random.default_rng(0).permutation(len(u))],np.arange(len(u))%(5 if split=='run' else len(u))))
    f=np.array([fold[q] for q in g])
    for s in 'LR':
        m=e.side.values==s
        for q in np.unique(f):
            tr=np.flatnonzero(m&(f!=q)); te=np.flatnonzero(m&(f==q))
            if not len(te) or len(set(y[tr]))<2: continue
            p1=PCA(4).fit(N[tr]); p2=PCA(4).fit(Hi[tr].reshape(-1,90)); h=feat(Hi,p2); Z={'1 now':feat(N,p1),'2 now-pre':h[:,-1],'3a hist 1s':summ(h[:,-10:]),'3b hist 2s':summ(h),'4 episode time':e.close.values[:,None],'5 width+effort':wd}; Z['3b+5']=np.concatenate([Z['3b hist 2s'],wd],1); Z['3b MLP']=Z['3b hist 2s']
            for n,z in Z.items():
                mod=MLPClassifier((8,),alpha=1.,max_iter=1500,random_state=0) if n=='3b MLP' else LogisticRegression(C=1.,max_iter=3000)
                P[n][te]=make_pipeline(StandardScaler(),mod).fit(z[tr],y[tr]).predict_proba(z[te])[:,1]
    return P
def auc(y,p,s):
    a=b=0
    for h in 'LR':
        m=(s==h)&np.isfinite(p); u,w=p[m&(y==1)],p[m&(y==0)]; a+=((u[:,None]>w).sum()+.5*(u[:,None]==w).sum()); b+=len(u)*len(w)
    return a/b if b else np.nan
def rec(y,p,s):
    a=b=0
    for h in 'LR':
        m=(s==h)&np.isfinite(p); u,w=p[m&(y==1)],np.sort(p[m&(y==0)])[::-1]
        if len(w): th=w[int(.02*len(w))]; a+=(u>th).sum(); b+=len(u)
    return a,b
out=[]; keep=[]; B=1000
def run(e,k,split,name,pat=True):
    e=e[(e.held>k)&(e.close+k<e['T'])].reset_index(drop=True); P=scores(e,k,split,pat); y,s=e.y.values,e.side.values; ix=[np.flatnonzero(e.run.values==r) for r in e.run.unique()]; rng=np.random.default_rng(0); bs=[np.concatenate([ix[i] for i in rng.integers(0,len(ix),len(ix))]) for _ in range(B)]
    base=np.array([auc(y[b],P['2 now-pre'][b],s[b]) for b in bs])
    for n in IN:
        q=np.array([auc(y[b],P[n][b],s[b]) for b in bs]); a,b=rec(y,P[n],s); dd=np.nanpercentile(q-base,[2.5,97.5]); ok=np.isfinite(P[n]); out.append(dict(set=name,split=split,pattern_removed=pat,k=k,input=n,miss=int((y[ok]==1).sum()),held=int((y[ok]==0).sum()),auc=auc(y,P[n],s),lo=np.nanpercentile(q,2.5),hi=np.nanpercentile(q,97.5),d_vs_2=auc(y,P[n],s)-auc(y,P['2 now-pre'],s),d_lo=dd[0],d_hi=dd[1],found=a,of=b))
    keep.append(e.assign(k=k,split=split,sel=name,**{n:P[n] for n in IN}))
main=d[d.set=='main']
for k in (3,5,10,20):
    for nm,e in (('main',main),('wide',d)):
        for sp in ('run','date'): run(e,k,sp,nm)
    run(main,k,'run','main',False)
o=pd.DataFrame(out); o.to_csv(ME/'out/touch_history2.csv',index=False,float_format='%.4g'); pd.concat(keep).to_csv(ME/'out/touch_history2_scores.csv',index=False,float_format='%.4g'); pd.set_option('display.width',240,'display.max_rows',500)
o['a']=o.apply(lambda r:f"{r.auc:.2f} [{r.lo:.2f},{r.hi:.2f}] {r.found}/{r.of}",axis=1)
for (nm,sp,pt),g in o.groupby(['set','split','pattern_removed']): print(f'\n{nm}, split by {sp}, pattern removed {pt}: AUC [95%], misses found at 2 % wrong; n miss/held per k',g[g.input=='2 now-pre'][['k','miss','held']].values.tolist()); print(g.pivot(index='input',columns='k',values='a').to_string())
print('\nhistory minus current step (3b - 2)'); print(o[o.input.isin(['3a hist 1s','3b hist 2s','3b MLP'])&o.pattern_removed][['set','split','k','input','d_vs_2','d_lo','d_hi']].round(3).to_string())
# slips: 5 steps before the onset vs time-matched firm holds
ev=pd.read_csv(R/'analysis/slip_diagnosis/events.csv'); ev=ev[ev.src=='real']; ev['run']=[r if r.startswith('eval_') else 'eval_'+r for r in ev.run]; hold=c[(c.label=='grasp')&c.run.isin(l[l.j6].run)]; sl=set(zip(ev.run,ev.side)); X=[];Y=[];G=[]; rng=np.random.default_rng(0)
for x in ev.itertuples():
    q=c[(c.run==x.run)&(c.side==x.side)&(c.close<x.onset)]
    if not len(q): print('no close for',x.run,x.side); continue
    k=int(x.onset-q.close.max()-5); pool=hold[(hold.held>k+25)&(hold.side==x.side)&~pd.Series(list(zip(hold.run,hold.side)),index=hold.index).isin(sl)]
    if k<20: continue
    for r,s,i,y in [(x.run,x.side,int(q.close.max()),1)]+[(z.run,z.side,int(z.close),0) for z in pool.sample(min(10,len(pool)),random_state=int(x.onset)).itertuples()]:
        a=states(r)[1][:,TAC[s]]; h=np.linalg.norm(a[i+k-19:i+k+1]-a[max(i-8,0):i-2].mean(0),axis=1)/1e4; X.append(h); Y.append(y); G.append(r)
X=np.array(X);Y=np.array(Y); f=pd.factorize(np.array(G))[0]%5; print('\nslips usable',Y.sum(),'controls',(1-Y).sum())
if Y.sum()>=5:
    for n,Z in (('now',np.log(X[:,-1:]+.02)),('history',np.stack([np.log(X[:,-1]+.02),X.mean(1),X[:,-1]-X[:,0],X.std(1),X.min(1)],1))):
        p=np.zeros(len(Y))
        for q in range(5): p[f==q]=make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced')).fit(Z[f!=q],Y[f!=q]).predict_proba(Z[f==q])[:,1]
        u,w=p[Y==1],p[Y==0]; print(n,'AUC 5 steps before a slip',round((u[:,None]>w).mean()+.5*(u[:,None]==w).mean(),2))
