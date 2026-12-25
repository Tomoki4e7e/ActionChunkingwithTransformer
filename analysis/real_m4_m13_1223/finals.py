"""Shuffled zoom grid: start | 4 frames before the first two-hand release (or last frame) | last frame -> zoom/final_*.jpg"""
from common import *
import cv2
key=json.load(open(OUT/'blind_key.json'));C=pd.read_csv(OUT/'closes.csv');cells=[]
for k,run in key.items():
    c=C[C.run==run];T=int(c['T'].iloc[0]);l,r=c[(c.side=='L')&(c.n==1)],c[(c.side=='R')&(c.n==1)]
    o=int(l.open.iloc[0]);o=o if o>0 else T-1
    ts=[0,max(o-8,0),min(o+25,T-1),T-1];row=[]
    for t in ts:
        im=cv2.imread(str(ONLINE/f'eval_{run}'/'inputs'/f'{t:06d}.png'));z=cv2.resize(im[0:100,70:230],None,fx=1.6,fy=1.6,interpolation=cv2.INTER_CUBIC);z=cv2.convertScaleAbs(z,alpha=1.6,beta=12)
        cv2.putText(z,f'#{k} t{t}',(3,155),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,0),1);row.append(z)
    cells.append(np.hstack(row))
for g in range(2):
    a=cells[g*20:g*20+20];cv2.imwrite(str(OUT/f'zoom/final_{g}.jpg'),np.vstack([np.hstack([a[2*i],np.zeros((160,12,3),np.uint8),a[2*i+1]]) for i in range(10)]),[1,90])
