"""train the 24 candidates on demos (5 folds), score held-out demos and, separately, the real records -> out/r_<struct>_<obj>.csv ; args: struct"""
from data import *
import time
OLDW=torch.as_tensor(np.exp(.01*A),dtype=torch.float32,device=DEV); tt=lambda x:torch.as_tensor(np.asarray(x),device=DEV)
c=pd.read_csv(PT/'out/closes.csv'); D=sorted({t for t in c.tag if t.startswith('demo_c')}); fold={t:i%5 for i,t in enumerate(D)}
class Trust(torch.nn.Module):
    def __init__(s,kind,mu,sg):
        super().__init__(); N=torch.nn; s.kind=kind; s.mu,s.sg=tt(mu),tt(sg); s.k=N.Parameter(torch.tensor(0.))
        if kind=='S1': s.f=N.Linear(1,1)
        elif kind=='S2': s.f=N.Sequential(N.Linear(5,16),N.Tanh(),N.Linear(16,1))
        elif kind=='S3': s.g=N.GRU(5,16,batch_first=True); s.f=N.Linear(16,1)
        else: s.f=N.Sequential(N.Linear(7,16),N.Tanh(),N.Linear(16,1))
        (s.f if kind in('S1','S3') else s.f[-1]).bias.data.fill_(-4.5)
    def hazard(s,F,E):      # (B,T,5),(B,T,50) -> (B,T,1) or (B,T,50)
        x=((F-s.mu)/s.sg).clamp(-5,5)
        if s.kind=='S1': y=s.f(x[...,:1])
        elif s.kind=='S2': y=s.f(x)
        elif s.kind=='S3': y=s.f(s.g(x)[0])
        else: a=(torch.arange(50,device=DEV)/25.-1)[None,None,:,None].expand(*E.shape,1); y=s.f(torch.cat([x[:,:,None].expand(-1,-1,50,-1),E[...,None],a],-1))[...,0]
        return torch.sigmoid(y).clamp(max=.999)
def trust(h):               # product of (1-h) over the steps after the plan was made
    B,T,K=h.shape; l=torch.log1p(-h); q=torch.arange(T,device=DEV)[:,None]-torch.arange(50,device=DEV)
    if K==1: L=torch.nn.functional.pad(l[...,0].cumsum(1),(1,0)); return torch.exp(L[:,1:,None]-L[:,(q.clamp(min=0)+1)])
    s=torch.arange(T,device=DEV)[:,None]+torch.arange(50,device=DEV); a=torch.arange(50,device=DEV)[None].expand(T,50); P=torch.where((s<T)&(a>0),l[:,s.clamp(max=T-1),a],torch.zeros((),device=DEV)).cumsum(2); return torch.exp(P[:,q.clamp(min=0),a])
def weights(m,F,E,ok,hz=None):
    h=m.hazard(F,E) if hz is None else hz[0]; k=torch.sigmoid(m.k) if hz is None else hz[1]; n=lambda t:(lambda w:w/w.sum(-1,keepdim=True).clamp(min=1e-12))(torch.where(ok,OLDW*t,torch.zeros((),device=DEV))); return n(trust(h)),n(trust(h*k))
out=lambda C,g,a:torch.cat([torch.einsum('bta,btaj->btj',a,C[...,:7]),torch.einsum('bta,bta->bt',g,C[...,7])[...,None]],-1)
def batch(S):
    T=max(len(s['C']) for s in S); p=lambda k,v=0:tt(np.stack([np.pad(s[k],[(0,T-len(s[k]))]+[(0,0)]*(s[k].ndim-1),constant_values=v) for s in S])); b={k:p(k) for k in ('C','ok','F','E','y')}; b['Zf'],b['zf']=p('Zf',np.nan),p('zf',np.nan); b['m']=tt(np.stack([np.arange(T)<len(s['C']) for s in S])); b['m'][:,:50]&=b['ok'][:,:50].sum(-1)>=20; b['c']=tt([s.get('c',10**6) for s in S]); b['ok'][...,0]=True; o=torch.where(b['ok'],OLDW,torch.zeros((),device=DEV)); b['w0']=o/o.sum(-1,keepdim=True); b['O0']=out(b['C'],b['w0'],b['w0']); g=(b['O0'][:,1:,7]-b['O0'][:,:-1,7]).abs()>.05; g=torch.nn.functional.pad(g.float(),(1,0)); b['em']=1+9*torch.nn.functional.max_pool1d(g[:,None],21,1,10)[:,0]; return b
PJ=[.1]
def shake(F,E,rg=None):    # per sequence: contact gain, offset, expected-contact offset; signals recomputed
    B=len(F); u=lambda a,b:(a+(b-a)*(torch.rand(B,1,device=DEV) if rg is None else tt(rg.random((B,1)).astype(np.float32)))); m=F[...,3]; m2=(m*u(.8,1.2)+u(-.2,.2)).clamp(min=0); d=m2-m; n=(torch.randn(B,1,device=DEV) if rg is None else tt(rg.standard_normal((B,1)).astype(np.float32)))*.2; return torch.stack([F[...,0]-d+n,F[...,1]-d+n,F[...,2]-d+n,m2,F[...,4]+n],-1),E-d[...,None]
AUG=[False]
def loss(m,b,obj,ps):
    f_,e_=shake(b['F'],b['E']) if AUG[0] else (b['F'],b['E']); g,a=weights(m,f_,e_,b['ok']); O=out(b['C'],g,a); M=b['m']; v=lambda x:(x*M).sum()/M.sum(); T=M.shape[1]
    if not ps and obj in('O1e','O3'): e=(O-b['O0']).abs().mean(-1)*b['em']; l=(e*M).sum()/M.sum()
    elif not ps: l=v((O-(b['O0'] if obj=='O1' else b['y'])).abs().mean(-1))
    elif obj in('O1','O1e'): k=torch.arange(T,device=DEV)[None]-b['c'][:,None]; on=M&(k>=3); pre=(A_[None,None]>k[...,None]); l=((g*pre).sum(-1)*on).sum()/on.sum()*.5+((a*pre).sum(-1)*on).sum()/on.sum()*.5
    else:
        k=torch.arange(T,device=DEV)[None]-b['c'][:,None]; on=(M&(k>=3))[...,None]&torch.isfinite(b['zf']); f=torch.isfinite(b['Zf']); Z=torch.nan_to_num(b['Zf']); l=0
        for w in (g,a): W_=w[...,None]*f; e=((W_*Z).sum(2)/W_.sum(2).clamp(min=1e-6)-torch.nan_to_num(b['zf'])).abs(); l=l+.5*(e*on).sum()/on.sum()
    j=((O[:,1:,:7]-O[:,:-1,:7]).abs()-(b['O0'][:,1:,:7]-b['O0'][:,:-1,:7]).abs()).clamp(min=0).mean(-1); return l+PJ[0]*(j*M[:,1:]).sum()/M[:,1:].sum()
A_=torch.arange(50,device=DEV)
def fit(kind,obj,lam,Nr,Ps,seed=0,steps=400):
    torch.manual_seed(seed); X=np.concatenate([s['F'] for s in Nr]); m=Trust(kind,X.mean(0),X.std(0)).to(DEV); o=torch.optim.Adam(m.parameters(),2e-2 if kind=='S1' else 1e-2); rg=np.random.default_rng(seed)
    bn=[batch(Nr[i::4]) for i in range(4)]; bp=batch(Ps)
    for i in range(steps): l=loss(m,bn[i%4],obj,0)+lam*loss(m,bp,obj,1); o.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); o.step()
    return m
@torch.no_grad()
def apply(ms,s,rg=None):          # mean hazard of the nets -> gripper width (m), arm (deg)
    b={k:tt(s[k])[None] for k in ('C','ok','F','E')}; b['ok'][...,0]=True
    if rg is not None: b['F'],b['E']=shake(b['F'],b['E'],rg)
    if ms=='now': w=torch.where(b['ok'],OLDW,torch.zeros((),device=DEV)); w=w/w.sum(-1,keepdim=True); O=out(b['C'],w,w)
    elif ms=='rule':
        import smooth_rule; wh,wa=smooth_rule.rule(s); O=out(b['C'],tt(wh.astype(np.float32))[None],tt(wa.astype(np.float32))[None])
    else: O=out(b['C'],*weights(None,None,None,b['ok'],(torch.stack([m.hazard(b['F'],b['E']) for m in ms]).mean(0),torch.stack([torch.sigmoid(m.k) for m in ms]).mean())))
    O=O[0].cpu().numpy(); i=H[s['h']]; return O[:,7]*sd[i[7]]+am[i[7]],np.rad2deg(O[:,:7]*sd[i[:7]]+am[i[:7]])
jump=lambda a:np.abs(np.diff(a,axis=0)).max(1) if len(a)>1 else np.zeros(1)
def score_closes(q,O,base):   # q closes with column tag,h ; O[tag,h]
    r={}; f=q[(q.miss==0)&(q.end-q.close>=40)]; r['wrong']=sum((O[x.tag,x.h][0][x.close+8:max(x.close+9,x.end-20)]>.035).any() for x in f.itertuples()); r['firm']=len(f); d=[]
    for x in q[q.n==1].itertuples():
        s=max(x.close-30,0); k=lambda o:np.flatnonzero(o[x.tag,x.h][0][s:x.close+10]<.025); a,b=k(O),k(base)
        if len(b): d.append((a[0] if len(a) else 99)-b[0])
    r['ontime']=100*np.mean(np.array(d)<=3); return r
def score_miss(q,O):
    m=q[(q.n==1)&(q.miss==1)]; r=dict(opens=sum((O[x.tag,x.h][0][x.close+3:min(x.close+21,x.end)]>.035).any() for x in m.itertuples()),miss=len(m)); r['armmiss']=np.percentile(np.concatenate([jump(O[x.tag,x.h][1][x.close:x.close+31]) for x in m.itertuples()]),99)
    s=[(O[x.tag,x.h][0][x.end:x.end+10]>=.025).all() for x in m.itertuples() if x.opened and x.end+10<=len(O[x.tag,x.h][0])]; r['stay'],r['stayn']=sum(s),len(s); return r
def score_pseudo(P,O):
    a=[(O[s['name']][0][s['c']+3:s['c']+21]>.035).any() for s in P if s['kind'].startswith('closed')]; b=[(O[s['name']][0][s['c']+15:s['c']+25]>=.025).all() for s in P if s['kind'].startswith('opens') and len(s['C'])>=s['c']+25]
    return dict(p_opens=100*np.mean(a),p_stay=100*np.mean(b),p_arm=np.percentile(np.concatenate([jump(O[s['name']][1][s['c']:]) for s in P]),99))
