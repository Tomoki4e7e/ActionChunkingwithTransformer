"""Left first close at 10/15 cm: pose of (13) misses vs hits vs (4) vs demos, per joint (deg)."""
from common import *
import sys;sys.path.insert(0,str(ROOT/'src'));from labels import L;from regrasp_reach_eval import demo_episodes,mark_closes
D=[dict(pos=e['pos'],S=e['S'][:,:18].copy()) for s in('train','test','eval') for e in demo_episodes(ROOT/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb',s)];mark_closes(D)
R=pd.read_csv(OUT/'runs.csv');r=[]
for q in R[R.pos>=10].itertuples():
    d=pd.read_csv(ONLINE/f'eval_{q.run}'/'inference.csv',usecols=[f'observed_{i}' for i in range(18)]).to_numpy();c=np.flatnonzero(d[:,7]<.0485)
    st=[t for t in range(q.Lc-15,q.Lc) if d[t,7]>.045][-1];a=np.rad2deg(d);r.append([q.model,q.pos,q.L1,q.run[-7:],q.Lc-st,q.open_y]+list(a[q.Lc,:7])+[np.sqrt(((a[q.Lc,:7]-a[max(q.Lc-10,0),:7])**2).mean())])
c=['model','pos','L1','run','stroke','y']+[f'j{i+1}' for i in range(7)]+['speed10'];r=pd.DataFrame(r,columns=c).sort_values(['pos','model','L1'])
pd.set_option('display.width',200);print(r.round(1).to_string());print(r.groupby(['pos','model','L1'])[c[4:]].mean().round(1).to_string())
for p in(10.,15.):
    x=np.array([np.rad2deg(e['S'][e['Lc'],:7]) for e in D if e['pos']==p and e['Lc']>=0]);print(p,'demo mean',x.mean(0).round(1),'sd',x.std(0).round(1))
