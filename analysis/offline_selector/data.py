"""Transitions from cache/ (definitions: README). load() -> list of episode dicts with plans, actions, rewards, events; feats(eps, train_mask) -> state inputs fitted on the training episodes."""
from base import *
from tactile_empty_pattern import EmptyPattern; from reach_set_eval import contact_label
H=5; HS=[0,2,4]; LAGS=[2,4,7,10]; PAT=EmptyPattern(R/'log/tactile_empty_pattern/both.npz'); PU=np.load(R/'log/tactile_empty_pattern/both.npz'); KEY={'L':'left','R':'right'}
NAMES=['avg','a0','b1','b2','b3','b4']; BANDS={'a0':(0,1),'b1':(1,5),'b2':(5,15),'b3':(15,30),'b4':(30,50)}
def closes(S):
    rows=[]
    for s in 'LR':
        C=S[:,TAC[s]].astype(float)-S[:5,TAC[s]].mean(0); w=S[:,W[s]]; t,n=1,0
        while t<len(S):
            if w[t]<.025 and w[t-1]>=.025:
                o=np.flatnonzero(w[t:]>.035); e=t+int(o[0]) if len(o) else len(S); x,y=min(t+8,e-5),min(e-2,t+23); n+=1
                rows.append(dict(side=s,n=n,close=t,open=e if len(o) else -1,label=contact_label(C[x:y].mean(0),PU[KEY[s]+'_u']) if y-x>=3 and x>t else 'short')); t=e
            t+=1
    return rows
def candidates(P):
    """(T,50,18) plans -> (T,6,H,18): for step t+h the plans of the band's ages; nan where a band has no plan yet (episode start)"""
    T=len(P); out=np.full((T,6,H,18),np.nan,np.float32); w=np.exp(-.01*np.arange(50))
    for h in range(H):
        ring=np.full((T,50,18),np.nan,np.float32)                       # plan of age a (made at t-a) for step t+h
        for a in range(50-h): ring[a:,a]=P[:T-a,a+h]
        ok=np.isfinite(ring[...,0]); n=ok.sum(1); x=np.where(ok[...,None],ring,0)
        g=np.where(ok,w[np.clip(n[:,None]-1-np.arange(50)[None],0,49)],0); out[:,0,h]=(x*g[...,None]).sum(1)/g.sum(1)[:,None]    # oldest plan weight 1, as the controller
        for k,(lo,hi) in enumerate(BANDS.values(),1):
            m=ok[:,lo:hi].sum(1); v=x[:,lo:hi].sum(1); out[m>0,k,h]=(v[m>0]/m[m>0,None])
    return out
def bits(w,now):
    """widths (...,H) -> closed (1) / open (0) targets with the controller's thresholds; between them the state stays (now = closed at present)"""
    b=np.empty(w.shape,np.float32); c=now.copy()
    for h in range(w.shape[-1]): c=np.where(w[...,h]<.025,1.,np.where(w[...,h]>.035,0.,c)); b[...,h]=c
    return b
def action(cmd,S):
    """cmd (T,...,H,18) -> (T,...,48): arm relative to the present pose at steps 1,3,5 (deg / 5) + closed targets"""
    ex=(slice(None),)+(None,)*(cmd.ndim-3); d=np.rad2deg(cmd[...,HS,:][...,ARMS]-S[:,ARMS][ex+(None,)])/5
    g=[bits(np.where(np.isfinite(cmd[...,W[s]]),cmd[...,W[s]],.03),np.broadcast_to((S[:,W[s]]<.03).astype(float)[ex],cmd.shape[:-2]))[...,HS] for s in 'LR']
    return np.concatenate([d.reshape(*d.shape[:-2],42),*g],-1).astype(np.float32)
def low(A):
    """(...,48) raw action -> (...,12): log size of each arm's move at steps 1,3,5 + gripper targets"""
    a=A[...,:42].reshape(*A.shape[:-1],3,2,7); return np.concatenate([np.log(np.linalg.norm(a,axis=-1)+.02).reshape(*A.shape[:-1],6),A[...,42:]*2-1],-1).astype(np.float32)
def exec_width(C):
    """executed widths of a binary run ramp over 3 steps; write the target of the ramp instead (.05 / 0)"""
    C=C.copy()
    for i in (7,16):
        w=C[:,i]; d=np.r_[0,np.diff(w)]; C[:,i]=np.where(d<-1e-4,0.,np.where(d>1e-4,.05,w))
    return C
def rewards(e,mode):
    T=e['T']; held=np.zeros((2,T)); r=np.full(T,-.01); empty=np.zeros((2,T))
    for q in e['closes']:
        i='LR'.index(q['side']); H_=min(q['open'] if q['open']>0 else T,q['slip'],T); c=q['close']+8
        if q['label']=='grasp': held[i,c:H_]=1
        elif q['label'] in('empty','none'):
            if mode=='R1' and c<T: r[c]-=.5
            empty[i,q['close']+3:min(q['open'] if q['open']>0 else T,T)]=1
    if mode=='R2': r-=.05*empty.sum(0)
    n=held.sum(0); r[1:]+=np.diff(n); end=T; term=False
    if e['dressed']:
        both=np.flatnonzero(n==2); op=(e['S'][:,7]>.035)&(e['S'][:,16]>.035)
        if len(both): z=np.flatnonzero(op[both[0]:]); end=both[0]+int(z[0]) if len(z) else T-1; term=True
        # the letting go right before the end is not a loss: undo the -1s after the last two-hand step
        if len(both): last=both[both<=end][-1] if (both<=end).any() else both[0]; d=np.r_[0,np.diff(n)]; r[last+1:end+1]-=np.minimum(d[last+1:end+1],0); r[min(end,T-1)]+=3
    return r.astype(np.float32),int(end),term,held,empty
_dev=None
def load(keep_plans=False):
    lab=usable().set_index('run'); v2=pd.read_csv(AUD/'labels_v2.csv').set_index('run'); ev=pd.read_csv(R/'analysis/slip_diagnosis/events.csv'); ev=ev[ev.src=='real']; E={}
    for x in ev.itertuples(): E.setdefault((x.run if x.run.startswith('eval_') else 'eval_'+x.run,x.side),[]).append(int(x.onset))
    L=lag(); eps=[]
    for f in sorted(CACHE.glob('*__*.npz')):
        z=np.load(f); src,name=f.stem.split('__',1); S=z['S'].astype(np.float32); T=len(S); real=src=='real'; e=dict(src=src,name=name,T=T,S=S,F=z['F'],F0=z['F0'],real=real)
        if real:
            l=lab.loc[name]; e.update(staged=bool(l.staged),date=str(l.date),binary=l.binary==True,m4='eval_m4' in name,ckpt=str(l.ckpt)[-70:]); C=z['C'].astype(np.float32); C=exec_width(C) if e['binary'] else C
            e['dressed']=name in v2.index and v2.outcome[name]=='dressed'; e['outcome']=v2.outcome.get(name)
        else:
            e.update(staged=False,date='demo',binary=True,m4=False,ckpt='demo',dressed=True,outcome='dressed'); k=max(1,round(L*.102/.134)); C=S[np.minimum(np.arange(T)+k,T-1),:18]
        c=closes(S)
        for q in c:
            if name=='eval_m13bin_normal_5cm_02' and q['side']=='R' and q['n']==1: q['label']='grasp'
            q['slip']=min([o for o in E.get((name,q['side']),[]) if q['close']<o<(q['open'] if q['open']>0 else T)] or [NONE])
        e['closes']=c; e['C']=C; P=z['P']; K=candidates(P); e['K']=K; e['cand']=action(K,S); e['cok']=np.isfinite(K[:,:,:,0]).all(2)
        i=np.minimum(np.arange(T)[:,None]+np.arange(H),T-1); e['act']=action(C[i],S)
        if keep_plans: e['P']=P
        for m in ('R1','R2'): e[m]=rewards(e,m)
        eps.append(e)
    return eps
def lag():
    f=OUT/'lag.txt'
    if f.is_file(): return float(f.read_text().split()[0])
    D=[]
    for g in sorted(CACHE.glob('real__*.npz'))[::4]: z=np.load(g); D.append((z['S'][:,ARMS],z['C'][:,ARMS]))
    err=[np.median(np.concatenate([np.rad2deg(np.linalg.norm(s[k:]-c[:len(c)-k],axis=1)) for s,c in D])) for k in range(1,41)]; k=int(np.argmin(err))+1
    f.write_text(f'{k} steps; median 14-joint distance command(t) to pose(t+k), k=1..40: '+' '.join(f'{x:.2f}' for x in err)); return float(k)
def touch(S):
    """per hand: contact (90) in 1000 counts, pattern removed, minus the first 5 frames"""
    X=PAT.apply(S.astype(np.float64)); return {s:(X[:,TAC[s]]-X[:5,TAC[s]].mean(0)).astype(np.float32)/1000 for s in 'LR'}
class Feat:
    """PCA and scaling fitted on the training episodes; __call__(S, F, F0, variant) works on arrays and, for simulations, on a causal history"""
    def __init__(f,eps):
        r=np.random.default_rng(0); pick=lambda k,j:np.concatenate([e[k][::7,j].astype(np.float32) for e in eps]); f.p={}
        for k in ('F','F0'):
            for j,n in ((0,32),(1,16),(2,16)):
                x=pick(k,j); m=x.mean(0); u=np.linalg.svd((x-m)[r.permutation(len(x))[:12000]],full_matrices=False)[2][:n]; f.p[k,j]=(m,u)
        for s in 'LR':
            x=np.concatenate([touch(e['S'])[s][::5] for e in eps]); x=x[np.linalg.norm(x,axis=1)>1]; f.p[s]=np.linalg.svd(x[r.permutation(len(x))[:12000]],full_matrices=False)[2][:4]
        f.sc={}
        for v in 'ABN': x=np.concatenate([f.raw(e['S'],e['F'],e['F0'],v)[::3] for e in eps]); f.sc[v]=(x.mean(0),x.std(0)+1e-3)
    def enc(f,F,k): return np.concatenate([(F[:,j].astype(np.float32)-f.p[k,j][0])@f.p[k,j][1].T for j in range(3)],1)
    def tnum(f,S):
        t=touch(S); return np.concatenate([np.c_[np.log1p(np.linalg.norm(t[s],axis=1)),t[s]@f.p[s].T/5] for s in 'LR'],1)    # (T,10)
    def hist(f,n):
        T=len(n); ref=np.empty_like(n); m=n[0]
        for t in range(T): m=m+(n[t]-m)/20; ref[t]=m
        i=np.maximum(np.arange(T)[:,None]-np.arange(11),0); w=n[i]; return np.concatenate([w[:,l]-ref for l in LAGS]+[w.mean(1)-ref,w.max(1)-ref,w.min(1)-ref,n-ref],1)
    def raw(f,S,F,F0,v):
        b=[f.enc(F if v!='N' else F0,'F' if v!='N' else 'F0'),S[:,:18],S[:,18:36]-S[:5,18:36].mean(0)]
        if v!='N': n=f.tnum(S); b.append(n)
        if v=='B': b.append(f.hist(n))
        return np.concatenate(b,1).astype(np.float32)
    def __call__(f,S,F,F0,v): x=f.raw(S,F,F0,v); m,s=f.sc[v]; return np.clip((x-m)/s,-6,6).astype(np.float32)
def folds(eps):
    n=sorted(e['name'] for e in eps if e['real'] and not e['staged'] and not e['m4']); p=np.random.default_rng(1).permutation(len(n)); f={n[j]:1+i%4 for i,j in enumerate(p)}
    return np.array([-1 if e['src']=='demo_train' else -2 if not e['real'] or e['staged'] else 0 if e['m4'] else f[e['name']] for e in eps])        # -1 always train, -2 never train
