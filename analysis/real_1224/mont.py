"""Compact blind montage of the sheets (crop x 40-280, y 0-135, 8 columns, scale 1): 4 runs per picture -> out/sheets/M_*.jpg. mont.py C05-C08 ..."""
from common import *
import sys,cv2; cv2.setNumThreads(1); K=pd.read_csv(OUT/'label_key.csv').set_index('id').run
n=lambda r: len(pd.read_csv(ONLINE/r/'inference.csv',usecols=['step']))
for a in sys.argv[1:]:
    i,j=[int(q[1:]) for q in a.split('-')]; B=[]
    for c in range(i,j+1):
        r=K[f'C{c:02d}']; T=n(r); ks=sorted({*range(0,min(T,601),25),*range(660,T,75),T-1})[3:]; t=[]
        for q,k in enumerate(ks):
            im=cv2.convertScaleAbs(cv2.imread(str(ONLINE/r/'inputs'/f'{k:06d}.png'))[:135,40:280],alpha=1.4,beta=8); cv2.putText(im,f'C{c:02d}.{q}',(3,12),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,255,255),1); t.append(im)
        while len(t)%8: t.append(np.zeros_like(t[0]))
        B+=[np.hstack(t[q:q+8]) for q in range(0,len(t),8)]+[np.full((6,1920,3),255,np.uint8)]
    cv2.imwrite(str(OUT/f'sheets/M_{i:02d}.jpg'),np.vstack(B),[1,88]); print(a,np.vstack(B).shape)
