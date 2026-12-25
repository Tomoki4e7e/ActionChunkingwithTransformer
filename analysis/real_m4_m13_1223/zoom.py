"""Zoomed crops (x 60-270, y 0-120, x3) for unclear closes: python zoom.py out.jpg run:t,t,t ..."""
from common import *
import cv2,sys
rows=[]
for a in sys.argv[2:]:
    run,ts=a.split(':');row=[]
    for t in ts.split(','):
        im=cv2.imread(str(ONLINE/f'eval_{run}'/'inputs'/f'{int(t):06d}.png'));c=cv2.resize(im[0:120,60:270],None,fx=2.4,fy=2.4,interpolation=cv2.INTER_CUBIC)
        c=cv2.convertScaleAbs(c,alpha=1.5,beta=12);cv2.putText(c,f'{run.replace("bin_normal","")} t{t}',(4,282),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,0),1);row.append(c)
    rows.append(np.hstack(row))
w=max(r.shape[1] for r in rows);cv2.imwrite(sys.argv[1],np.vstack([np.pad(r,((0,0),(0,w-r.shape[1]),(0,0))) for r in rows]),[1,90])
