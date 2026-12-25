"""Left edge of the sock opening (x px, first frame) by model and first left grasp: is the sock placed differently in the missed runs?"""
from common import *
import cv2
from scipy.stats import mannwhitneyu as mw
R=pd.read_csv(OUT/'runs.csv');x=[]
for r in R.itertuples():
    g=cv2.imread(str(ONLINE/f'eval_{r.run}'/'inputs/000000.png')).astype(float).mean(-1);y=int(r.open_y);v=[]
    for k in range(y+4,y+13):       # rows just below the opening; walk left from the foot centre while dark
        c=137
        while c>85 and g[k,c]<75: c-=1
        v.append(c)
    x.append(np.median(v))
R['edge']=x;R['miss']=R.L1=='miss';Q=R[R.pos>=10]
print(Q[['run','pos','open_y','edge','L1']].to_string());print(Q.groupby(['pos','model','miss'])[['open_y','edge']].agg(['mean','min','max','count']).round(1).to_string())
for p,z in Q.groupby('pos'):
    print(p,'model p',[round(mw(z[z.model=='m4'][c],z[z.model=='m13'][c])[1],2) for c in('open_y','edge')]); z=z[z.model=='m13'];print('  miss vs hit in m13 p',[round(mw(z[z.miss][c],z[~z.miss][c])[1],2) for c in('open_y','edge')])
