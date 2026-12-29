from common import *
from sklearn.decomposition import PCA; from sklearn.linear_model import RidgeCV; from sklearn.preprocessing import StandardScaler,PolynomialFeatures,FunctionTransformer; from sklearn.pipeline import make_pipeline
SC=Path('/tmp/claude-1000/-home-airec-catkin-ws-src-inoue/06a36025-befa-5734-abb4-f5c35a39c8a7/scratchpad/img'); CLIP=FunctionTransformer(lambda x:np.clip(x,-4,4)); JT=G['arm']+G['width']
def load(p): z=np.load(SC/f'{p}.npz'); K=pd.DataFrame(z['K'],columns=['name','src','h','c','s','t','kind']).astype(dict(c=int,s=int,t=int)); K['lag']=K.t-K.c; return z['F'].astype(np.float32),z['I'].astype(np.float32),z['Q'][:,:216],z['Q'][:,216:],K
def build(h,raw=False,npc=128,seed=0):
    """h -> demo frames of that hand, real frames, and functions map->PCs, (map,joints)->whitened deviation from the image expected at these joints"""
    F,I,X,Y,K=load('demo'); s=(K.h==h).to_numpy(); V=(I if raw else F)[s].reshape(s.sum(),-1); X,Y,K=X[s],Y[s],K[s].reset_index(drop=True); tr=((K.kind=='clean')&(K.src=='train')).to_numpy()
    sc=StandardScaler().fit(V[tr]) if not raw else StandardScaler(with_std=False).fit(V[tr]); pc=PCA(npc,random_state=0,svd_solver='randomized').fit(sc.transform(V[tr])); P=lambda v:pc.transform(sc.transform(v)); Z=P(V)
    names=K.name[tr].unique(); fold=dict(zip(np.random.default_rng(seed).permutation(names),np.arange(len(names))%5)); f=np.array([fold.get(n,-1) if t else -1 for n,t in zip(K.name,tr)])
    mk=lambda:make_pipeline(StandardScaler(),CLIP,PolynomialFeatures(2,include_bias=False),StandardScaler(),RidgeCV(np.logspace(0,5,11)))
    M=[mk().fit(X[tr&(f!=k)][:,JT],Z[tr&(f!=k)]) for k in range(5)]; E=np.stack([m.predict(X[:,JT]) for m in M]); exp=E.mean(0); i=np.flatnonzero(f>=0); exp[i]=E[f[i],i]; D=Z-exp
    w=PCA(48,whiten=True,random_state=0).fit(D[tr]); dev=lambda z,x:w.transform(z-np.mean([m.predict(x[:,JT]) for m in M],0)); r2=1-(D[tr]**2).sum()/((Z[tr]-Z[tr].mean(0))**2).sum()
    return dict(X=X,Y=Y,K=K,Z=Z,D=w.transform(D),tr=tr,P=P,dev=dev,r2=r2,var=pc.explained_variance_ratio_.sum())
