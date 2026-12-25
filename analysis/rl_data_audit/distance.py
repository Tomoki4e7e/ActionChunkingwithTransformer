"""Is 'hand to opening distance in the image' a usable goal / reward? First closes of all executed runs after the joint_6 fix.
hand = joint->pixel fit (scene_shift_fit.npz) at the close; opening = regrasp_attention/opening.py (colour rule) at close-5 and in frame 0. offset - median offset of firm grasps (same side) -> error px."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import sys; from pathlib import Path
R=Path(__file__).resolve().parents[2]; ME=Path(__file__).resolve().parent; sys.path[:0]=[str(R/'analysis/regrasp_attention'),str(R/'src')]
import numpy as np,pandas as pd,cv2; cv2.setNumThreads(2)
from opening import opening
from sklearn.metrics import roc_auc_score as auc
F=dict(np.load(R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb/scene_shift_fit.npz')); SD={'L':'left','R':'right'}; ARM={'L':slice(0,7),'R':slice(9,16)}
def px(s,q): return np.asarray(q)[...,ARM[s]]@F[f'J_{SD[s]}'].T+F[f'b_{SD[s]}']
if __name__=='__main__':
    l=pd.read_csv(ME/'out/labels.csv'); c=pd.read_csv(ME/'out/closes_all.csv'); l=l[l.j6]; c=c[c.run.isin(l.run)&(c.n==1)]; rows=[]
    for r in c.itertuples():
        S=pd.read_csv(R/f'output/online/{r.run}/inference.csv',usecols=[f'observed_{i}' for i in range(18)])[[f'observed_{i}' for i in range(18)]].to_numpy(); h=px(r.side,S[r.close]); im=lambda t:cv2.imread(str(R/f'output/online/{r.run}/inputs/{t:06d}.png'))
        o=opening(im(max(r.close-5,0))); o0=opening(im(0)); e=(lambda o:(np.nan,np.nan) if o is None else tuple(o[:2] if r.side=='L' else o[2:])); a,b=e(o),e(o0)
        rows.append(dict(run=r.run,side=r.side,label=r.label,close=r.close,hx=h[0],hy=h[1],ox=h[0]-a[0],oy=h[1]-a[1],ox0=h[0]-b[0],oy0=h[1]-b[1],movx=a[0]-b[0],movy=a[1]-b[1]))
    d=pd.DataFrame(rows).merge(l[['run','staged','binary','date']],on='run')
    for s,g in d.groupby('side'):
        m=g[(g.label=='grasp')&~g.staged][['ox','oy']].median(); d.loc[g.index,'err']=np.hypot(g.ox-m.ox,g.oy-m.oy); d.loc[g.index,'errx']=(g.ox-m.ox); d.loc[g.index,'erry']=(g.oy-m.oy); print(s,'firm offset',m.values.round(1))
    d.to_csv(ME/'out/distance.csv',index=False,float_format='%.4g'); print('opening found at close-5:',d.ox.notna().sum(),'/',len(d),' frame 0:',d.ox0.notna().sum())
    d['miss']=d.label.isin(['empty','none']); print(d.groupby(['side','staged','label'])[['err','errx','erry','movx','movy']].agg(['median','std','count']).round(1).to_string())
    for b in (True,None):
        for s in 'LR':
            q=d[(d.side==s)&~d.staged&d.err.notna()&d.label.isin(['empty','none','grasp'])]; q=q[q.binary.astype(str)=='True'] if b else q; print('binary runs' if b else 'all',s,'n miss',q.miss.sum(),'firm',(~q.miss).sum(),'AUC of distance (miss farther)',round(auc(q.miss,q.err),2))
