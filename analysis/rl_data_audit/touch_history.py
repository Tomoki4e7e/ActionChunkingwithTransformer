"""Does the touch history since the close add to the current touch for miss vs held? Labels from pictures / the person, NOT from touch.
Question of the owner 2026-12-24. First closes, binary-gripper natural runs after the joint_6 fix. Run-grouped 5-fold CV. -> out/touch_history.csv"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import sys; from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
ME=Path(__file__).resolve().parent; R=ME.parents[1]; sys.path.insert(0,str(R/'analysis/real_m4_m13_1223'))
from labels import L
v=pd.read_csv(ME/'out/labels_v2.csv').merge(pd.read_csv(ME/'out/labels.csv',low_memory=False)[['run','binary']]); v=v[(v.binary.astype(str)=='True')&(v.confidence=='high')]
c=pd.read_csv(ME/'out/closes_all.csv'); c1=c[c.n==1].set_index(['run','side']); ncl=c.groupby(['run','side']).size()
HAND={}
for x in L.itertuples():
    for s,l in (('L',x.L1),('R',x.R1)):
        if not x.uncertain and l in('firm','miss'): HAND['eval_'+x.run,s]=int(l=='miss')
for x in v[v.source!='image_judged_1223'].itertuples():
    for s in 'LR':
        if (x.run,s) not in c1.index: continue
        held={'dressed':1,'both_held':1,'left_only':int(s=='L'),'right_only':int(s=='R'),'fail':0}.get(x.outcome)
        if held is None or (held and ncl[x.run,s]>1 and c1.loc[(x.run,s)].held<100): continue
        HAND[x.run,s]=1-held
PAT=np.load(R/'log/tactile_empty_pattern/both.npz'); TAC={'L':slice(126,216),'R':slice(36,126)}; KEY={'L':'left','R':'right'}; KM=25; X=[];Y=[];G=[];M=[]
cols=[f'observed_{i}' for i in range(36,216)]; cache={}
for (r,s),y in HAND.items():
    if (r,s) not in c1.index: continue
    q=c1.loc[(r,s)]
    if q.held<KM+1: M.append((r,s,y,int(q.held))); continue
    if r not in cache: cache[r]=pd.read_csv(R/f'output/online/{r}/inference.csv',usecols=cols)[cols].to_numpy()
    S=cache[r]; a=S[:,:90] if s=='R' else S[:,90:]; a=a-a[:5].mean(0); i=int(q.close); w=a[max(i-5,0):i+KM+1]
    if len(w)<KM+6: continue
    X.append(w/1e4); Y.append(y); G.append(r); M.append((r,s,y,-1))
X=np.array(X);Y=np.array(Y);G=np.array(G); sd=np.array([m[1] for m in M if m[3]==-1]); U=np.stack([PAT[KEY[s]+'_u']/np.linalg.norm(PAT[KEY[s]+'_u']) for s in sd])
print('first closes',len(Y),'miss',Y.sum(),'held',(1-Y).sum(),'runs',len(set(G)),'| opened before',KM,'steps, left out:',[(m[2],m[3]) for m in M if m[3]>=0])
n=np.linalg.norm(X,axis=2); pr=np.einsum('ntd,nd->nt',X,U); res=np.sqrt(np.maximum(n**2-pr**2,0)); cos=pr/np.maximum(n,1e-6); F=np.stack([np.log1p(n),cos,np.log1p(res)],2)   # frames c-5..c+25
def cv(Z,C=1.):
    p=np.zeros(len(Y))
    for tr,te in GroupKFold(5).split(Z,Y,G): p[te]=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=3000)).fit(Z[tr],Y[tr]).predict_proba(Z[te])[:,1]
    return p
def rep(p): 
    rng=np.random.default_rng(0); g=np.unique(G); ix={q:np.flatnonzero(G==q) for q in g}; b=[]
    for _ in range(500):
        i=np.concatenate([ix[q] for q in rng.choice(g,len(g))]); 
        if 0<Y[i].sum()<len(i): b.append(roc_auc_score(Y[i],p[i]))
    h=p[Y==0]; th=np.sort(h)[int(np.ceil(.98*len(h)))-1]; return roc_auc_score(Y,p),*np.percentile(b,[2.5,97.5]),(p[Y==1]>th).mean()
rows=[]
for k in (1,2,3,4,6,8,10,15,20,25):
    t=5+k; now=F[:,t]; h=F[:,5:t+1]; hist=np.concatenate([now,h.mean(1),h.max(1),h.min(1),h[:,-1]-h[:,0]],1)
    raw=X[:,t]; rh=np.concatenate([X[:,t],X[:,5:t+1].mean(1),X[:,t]-X[:,5]],1)
    for nm,Z,C in (('now, 3 numbers',now,1),('history, 3 numbers',hist,1),('now, 90 taxels',raw,.01),('history, 90 taxels',rh,.01)): rows.append((k,nm,*rep(cv(Z,C))))
d=pd.DataFrame(rows,columns=['k','input','auc','lo','hi','recall_at_2pct_false']); d.to_csv(ME/'out/touch_history.csv',index=False,float_format='%.3f'); pd.set_option('display.width',200); print(d.pivot(index='k',columns='input',values='auc').round(3).to_string()); print(d.pivot(index='k',columns='input',values='recall_at_2pct_false').round(2).to_string()); print(d[d.k.isin([2,6,20])].round(3).to_string())
for s in 'LR': print(s,'median norm by k  miss/held',[(k,round(float(np.median(n[(sd==s)&(Y==1),5+k])),2),round(float(np.median(n[(sd==s)&(Y==0),5+k])),2)) for k in (0,1,2,4,8,20)],'cos to finger-on-finger',[(k,round(float(np.median(cos[(sd==s)&(Y==1),5+k])),2),round(float(np.median(cos[(sd==s)&(Y==0),5+k])),2)) for k in (2,8,20)])
