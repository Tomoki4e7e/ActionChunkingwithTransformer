"""z.py out.jpg run k0 k1 step [cols]: enlarged top part of the picture with step, widths (mm)"""
from common import *
import sys,cv2
o,r,a,b,s=sys.argv[1:6]; c=int(sys.argv[6]) if len(sys.argv)>6 else 5; p=ONLINE/f'eval_m4r2bin_m4r2_trial_{r}'; W=pd.read_csv(p/'inference.csv',usecols=['observed_7','observed_16']).to_numpy()*1000; t=[]
for k in range(int(a),min(int(b),len(W)),int(s)):
    im=cv2.imread(str(p/'inputs'/f'{k:06d}.png'))[0:125,60:260]; im=cv2.convertScaleAbs(cv2.resize(im,None,fx=1.9,fy=1.9,interpolation=cv2.INTER_CUBIC),alpha=1.7,beta=14); cv2.putText(im,f't{k} L{W[k,0]:.0f} R{W[k,1]:.0f}',(4,230),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1); t.append(im)
while len(t)%c: t.append(np.zeros_like(t[0]))
cv2.imwrite(str(OUT/'sheets'/o),np.vstack([np.hstack(t[i:i+c]) for i in range(0,len(t),c)]),[1,90])
