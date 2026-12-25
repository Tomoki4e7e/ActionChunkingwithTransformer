from edit import *
import re
R=pd.read_csv(ME/'run2.csv'); z=np.load(ME/'run2.npz'); A=z['A']; F=z['F'].astype(np.float32); si=(R.side=='R').astype(int).values
a=A[np.arange(len(R)),si]  # n,5,T,2
gx=(a[:,1]-a[:,2])[...,0]/24; gy=(a[:,3]-a[:,4])[...,1]/20
for n,g in (('x',gx),('y',gy)):
    for k in (4,9,19,29,49): R[f'g{n}{k+1}']=g[:,k]
# at (about) the closing moment
d=R.phase.map(lambda s:{'A':5,'D':5,'G':5}.get(s,int(re.sub(r'\D','',s) or 5))); d=np.where(R.phase=='C',20,d); ix=np.clip(d-1,0,A.shape[3]-1); R['gx_close']=gx[np.arange(len(R)),ix]; R['gy_close']=gy[np.arange(len(R)),ix]
c=[k for k in R if k.startswith('g')]; print(R.groupby(['model','side','phase'])[c].median().round(2).assign(n=R.groupby(['model','side','phase']).size()).to_string())
from probe import fit
for m in ('m4','m13'):
    q=dict(np.load(ME/f'probe_{m}.npz')); tr=q['sp']=='train'; pi=fit(q['X'].astype(np.float32).reshape(len(tr),-1)[tr],q['Y'][tr],q['ep'][tr],[1e-3,1e-2,1e-1,1,10]); s=(R.model==m).values; o=pi(F[s].reshape(s.sum()*5,-1)).reshape(-1,5,2)
    R.loc[s,'rx']=(o[:,1]-o[:,2])[:,0]/24; R.loc[s,'ry']=(o[:,3]-o[:,4])[:,1]/20
print('read-out response to shift (1 = fully seen)'); print(R.groupby(['model','phase'])[['rx','ry']].median().round(2).to_string()); R.to_csv(ME/'run2_scored.csv',index=False)
