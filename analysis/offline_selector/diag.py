"""Diagnostics (ii)-(v) of the README -> printed"""
from eval_open import *
import torch; from live import Models; import train as Tn; from train import D
M=Models(); fo=ix['fold']; ju=ix['judge']
def qnet(cfg,k,X,A):
    o=[]
    for s in range(3):
        Q,v,lw=M.net(cfg,k*3+s); 
        with torch.no_grad(): z=torch.cat([X[v],torch.as_tensor(low(A) if lw else np.concatenate([np.clip((A[:,:42]-M.am)/M.asd,-8,8),A[:,42:]*2-1],1).astype(np.float32),device=D)],1)[None]; o.append(torch.stack([n(z)[0,:,0] for n in Q]).amin(0).cpu().numpy())
    return np.stack(o)
rows=[]; leak={'A':[],'B':[],'hist':[],'B-A touch only':[]}; Y=[];
cfgs=[f'{r}-{a}-{v}{l}' for r in ('R1','R2') for a in ('IQL','MC') for v in 'ABN' for l in ('','-low') if (OUT/f'models/{r}-{a}-{v}{l}.pt').is_file()]+['R1-IQL-B-nodemo']
for i,e in enumerate(eps):
    if fo[i]<0: continue
    T=e['T']; k=int(ju[i]); f=M.feat[k]; P=[]
    for q in e['closes']:
        if q['label'] in('empty','none'): t=np.arange(q['close']+3,min(q['close']+21,q['open'] if q['open']>0 else T,T-H)); y=1
        elif q['label']=='grasp': t=np.arange(q['close']+10,min(q['open'] if q['open']>0 else T,q['slip'],T)-20,5); y=0
        else: continue
        P+=[(a,'LR'.index(q['side']),y,q['n'],q['close']) for a in t]
    if not P: continue
    P=np.array(P); X={v:torch.as_tensor(f(e['S'],e['F'],e['F0'],v)[P[:,0]],device=D) for v in 'ABN'}; A0=np.nan_to_num(e['cand'][P[:,0],0]).copy(); A1=A0.copy()
    for h in (0,1): m=P[:,1]==h; A0[np.ix_(m,42+3*h+np.arange(3))]=1; A1[np.ix_(m,42+3*h+np.arange(3))]=0
    for c_ in cfgs:
        d=qnet(c_,k,X,A1)-qnet(c_,k,X,A0); rows.append(pd.DataFrame(dict(cfg=c_,ep=i,side=P[:,1],y=P[:,2],n=P[:,3],close=P[:,4],d0=d[0],d1=d[1],d2=d[2],m4=e['m4'])))
d=pd.concat(rows); d['d']=d[['d0','d1','d2']].mean(axis=1); g=d.groupby(['cfg','ep','side','close','y','n','m4'])[['d0','d1','d2','d']].mean().reset_index(); o=[]
for c_,x in g.groupby('cfg'):
    m,h=x[x.y==1],x[x.y==0]; o.append(dict(cfg=c_,misses=len(m),holds=len(h),dQ_empty=m.d.median(),dQ_hold=h.d.median(),open_better_empty=(m.d>0).mean(),open_better_hold=(h.d>0).mean(),AUC=auc(m.d.values,h.d.values),AUC_seeds=[round(auc(m[s].values,h[s].values),2) for s in ('d0','d1','d2')],first_miss_better=(m[m.n==1].d>0).mean()))
print('(ii) Q(avg with this hand OPEN) - Q(avg with it CLOSED), per close, held-out critic'); print(pd.DataFrame(o).round(3).to_string(index=False))
q=np.load(SD/'CTRL-IQL-A.npz')['q']; print('\n(iii) positive control')
dn=[]
for e in eps: S=e['S'][:,ARMS]; v=S[np.minimum(np.arange(e['T'])+20,e['T']-1)]-S; v=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),np.deg2rad(1.5)); dn.append((e['cand'][:,:,28:42]*v[:,None]).sum(-1))
L=np.concatenate(dn); m=nat&(ph!='start')&cok.all(1)&(np.nanmax(L,1)-np.nanmin(L,1)>.2); rk=lambda a:a.argsort(-1).argsort(-1); r=[np.mean([np.corrcoef(a,b)[0,1] for a,b in zip(rk(q[s][m][::7]),rk(L[m][::7]))]) for s in range(3)]; print('within-step rank correlation of Q with the true lead, per seed',np.round(r,2),'; best candidate picked',[round(float((q[s][m].argmax(1)==L[m].argmax(1)).mean()),2) for s in range(3)],'(chance .17); lead of the pick / mean / best (deg-units)',[round(float(L[m][np.arange(m.sum()),q[s][m].argmax(1)].mean()),2) for s in range(3)],L[m].mean().round(2),L[m].max(1).mean().round(2))
m2=m&m4; print('  on ④ runs: rank corr',[round(float(np.mean([np.corrcoef(a,b)[0,1] for a,b in zip(rk(q[s][m2]),rk(L[m2]))])),2) for s in range(3)])
print('\n(iv) step number read from the state by ridge regression, trained on folds 1-4, tested on fold-0 runs (R2)')
tr=[i for i in range(len(eps)) if fo[i]>0]; te=[i for i in range(len(eps)) if fo[i]==0]; f=M.feat[0]; get=lambda I,v:np.concatenate([f(eps[i]['S'],eps[i]['F'],eps[i]['F0'],v) for i in I]); yt=np.concatenate([np.arange(eps[i]['T']) for i in tr]).astype(float); ye=np.concatenate([np.arange(eps[i]['T']) for i in te]).astype(float)
Bt,Be=get(tr,'B'),get(te,'B'); parts={'A all':slice(0,110),'encoder only':slice(0,64),'joints':slice(64,82),'torque':slice(82,100),'touch now':slice(100,110),'history only':slice(110,190),'B all':slice(0,190)}
for n,s in parts.items(): a=np.c_[Bt[:,s],np.ones(len(Bt))].astype(float); w=np.linalg.solve(a.T@a+100*np.eye(a.shape[1]),a.T@yt); z=np.c_[Be[:,s],np.ones(len(Be))]@w; print(f'   {n:14s} R2 {1-((ye-z)**2).mean()/ye.var():.2f}')
print('\n(v) support limit x1 / x3 / x10 / x30: share of natural steps with the candidate inside;  median distance / limit'); 
for k in (1,3,10,30): u=(B['dist']<=k)&(B['pg']>=.01)&cok; print(k,'natural',dict(zip(NAMES,u[nat&(ph!='start')].mean(0).round(2))),'④',dict(zip(NAMES,u[m4&(ph!='start')].mean(0).round(2))))
print('median distance / limit: natural',np.median(B['dist'][nat&(ph!='start')],0).round(1),'④',np.median(B['dist'][m4&(ph!='start')],0).round(1),'logged',np.median(B['own'][nat]).round(2)); print('gripper target of the candidate has p < .01, by phase'); print(pd.DataFrame({p:(B['pg'][nat&(ph==p)]<.01).mean(0) for p in ('1 reach','2 close','3 empty','4 hold','5 pull-up')},index=NAMES).T.round(2).to_string())
