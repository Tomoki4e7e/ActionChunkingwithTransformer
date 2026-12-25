"""v2: coherence distance, support score and the sequential choice (definitions: README, section v2)."""
from data import *
import pickle,re
OUT2=ME/'out_v2'; OUT2.mkdir(exist_ok=True); (OUT2/'models').mkdir(exist_ok=True); (OUT2/'scores').mkdir(exist_ok=True)
SDA=np.asarray(pickle.load(open(CK.parent/'dataset_stats.pkl','rb'))['action_std'])[:18].astype(np.float32); LN=np.log(.01)
def path(kind,cfg): return next(p for p in (o/kind/f"{cfg}.{'pt' if kind=='models' else 'npz'}" for o in (OUT2,OUT)) if p.is_file())
def parse(cfg):
    """name -> (lam, arm only); R1-IQL-B-c0.03[arm]"""
    m=re.search(r'-c([0-9.]+)(arm)?',cfg); return (float(m[1]),bool(m[2])) if m else (0.,False)
def pairD(K):
    """(T,6,H,18) -> (T,6 previous,6 new,2): squared distance of the new command to the successor of the previous candidate; all 18 outputs / arm only. Row 0 = 0"""
    d=np.zeros((len(K),6,6,2),np.float32); x=((K[1:,None,:,0]-K[:-1,:,None,1])/SDA)**2; d[1:,...,0]=x.sum(-1); d[1:,...,1]=x[...,ARMS].sum(-1); return d
def logged(e):
    """expected successor u of the logged command per step (first: the command itself) and the cost D (T,2)"""
    C,K=e['C'],e['K']; u=C[:,:18].copy(); u[1:]=C[:-1]+K[:-1,0,1]-K[:-1,0,0]; x=((C-u)/SDA)**2; return u,np.stack([x.sum(-1),x[:,ARMS].sum(-1)],-1)
def ufeat(u,S): return np.clip((u-S[:,:18])/SDA,-6,6).astype(np.float32)
def oos(dist,pg): return np.maximum(dist,np.log(np.maximum(pg,1e-30))/LN)      # <= 1 inside the support
def pick(q,cost,cok,score,keep,mask):
    """one step, B choices: q, cost, cok, score (B,6); keep, mask (B,)"""
    ok=cok.copy(); ok[:,0]&=keep; ins=ok&(score<=1); use=np.where(mask[:,None],ins,ok); r=np.where(use,q-cost,-np.inf).argmax(1); fb=np.where(keep,0,np.where(ok,score,np.inf).argmin(1)); return np.where(use.any(1),r,fb),use.any(1)
class Cfg:
    """rule 'name|seed|mask|keep'; name = critic, RND, LOS, GREEDY, GREEDYarm, or fixed candidate (without |)"""
    def __init__(s,rules):
        z=[r.split('|') for r in rules]; s.name=[a[0] for a in z]; s.seed=np.array([int(a[1]) for a in z]); s.mask=np.array([a[2]=='1' for a in z]); s.keep=np.array([a[3]=='1' for a in z])
        p=[(1.,n=='GREEDYarm') if n[:6]=='GREEDY' else parse(n) for n in s.name]; s.lam=np.array([a for a,_ in p],np.float32); s.arm=np.array([int(b) for _,b in p])
def seq(eps,rules,scores,score,cok):
    """open loop on the recorded states: (R,N) choices; scores: critic name -> (3,N,6); score (N,6) support score. Also share of steps where the choice came from the score, not the fallback"""
    c=Cfg(rules); R=len(rules); N=len(cok); q=np.zeros((N,R,6),np.float32)
    for j,n in enumerate(c.name):
        if n=='RND': q[:,j]=np.random.default_rng(100+c.seed[j]).random((N,6))
        elif n in scores: q[:,j]=scores[n][c.seed[j]]
        elif n not in('LOS','GREEDY','GREEDYarm'): raise KeyError(n)
    ch=np.zeros((R,N),np.int8); fr=np.zeros((R,N),bool); cost=np.zeros((R,N),np.float32); g=0; r=np.arange(R)
    los=np.array([n=='LOS' for n in c.name])
    for e in eps:
        D=np.nan_to_num(pairD(e['K']),nan=1e6); p=np.zeros(R,int)
        for t in range(e['T']):
            d=D[t,p][r,:,c.arm]; sc=np.repeat(score[g][None],R,0); 
            a,f=pick(q[g],c.lam[:,None]*d,np.repeat(cok[g][None],R,0),np.where(los[:,None],sc+1e3,sc),c.keep,c.mask); cost[:,g]=D[t,p,a,0]; ch[:,g]=a; fr[:,g]=f; p=a; g+=1
    return ch,fr,cost
