from common import *
from scipy.signal import savgol_filter
def label(S,q):
    ev=sorted(q[h][0][0] for h in 'LR'); ed=[0,*ev,len(S)-1]; Q=savgol_filter(S[:,G['arm']],7,2,axis=0); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(Q,axis=0),axis=1))]; y=np.zeros(len(S))
    for i,(a,b) in enumerate(zip(ed[:-1],ed[1:])): y[a:b+1]=(i+(d[a:b+1]-d[a])/max(d[b]-d[a],1e-6))/3
    return y
class P(torch.nn.Module):
    def __init__(s,n,k=8): super().__init__(); N=torch.nn; s.e=N.Sequential(N.Linear(n,128),N.ReLU(),N.Dropout(.2),N.Linear(128,64),N.ReLU(),N.Linear(64,k)); s.d=N.Sequential(N.ReLU(),N.Linear(k,1))
    def forward(s,x): return s.d(s.e(x))
def train(D,c,seeds=3): X=np.concatenate([prep(S)[:,c] for _,S,_ in D]); Y=np.concatenate([label(S,q) for _,S,q in D])[:,None]*3; return [fit(lambda:P(len(c)),X,Y,seed=s,loss='l1') for s in range(seeds)]
def latent(nets,X):
    with torch.no_grad(): return np.concatenate([n.e(torch.as_tensor(np.asarray(X,np.float32),device=DEV)).cpu().numpy() for n in nets],1)
def split():
    a=[(n,S,clean(S)) for n,S in demos('train')]; b=[(n,S,clean(S)) for s in('eval','test') for n,S in demos(s)]; return a,b
ALL=sum(G.values(),[])
