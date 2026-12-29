"""overview of a run: 20 frames + traces (contact, widths, hand travel, commanded travel) -> out/sheets/<run>.jpg   usage: sheet.py run..."""
import sys; from pathlib import Path; OWN=Path(__file__).resolve().parent; R=OWN.parents[1]; sys.path[:0]=[str(R/'analysis/slip_diagnosis'),str(R/'analysis/real_1224/ensemble_cause')]
import numpy as np,pandas as pd,cv2,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from detect import contact; from common import pos
for r in sys.argv[1:]:
    S=np.load(OWN/f'cache/state_{r}.npy'); d=pd.read_csv(R/'output/online'/r/'inference.csv',usecols=['step']+[f'predicted_{i}' for i in range(18)]); T=len(S); P=d[[f'predicted_{i}' for i in range(18)]].to_numpy(); ks=np.linspace(0,T-1,20).astype(int); im=[]
    for k in ks: x=cv2.imread(str(R/'output/online'/r/'inputs'/f'{int(d.step[k]):06d}.png'))[:200]; x=cv2.convertScaleAbs(x,alpha=1.3,beta=8); cv2.putText(x,str(k),(3,16),0,.55,(0,255,255),2); im.append(x)
    top=np.vstack([np.hstack(im[i:i+5]) for i in range(0,20,5)])
    f,a=plt.subplots(3,1,figsize=(16,6),sharex=True); 
    for s,w,A,c in (('L',7,slice(0,7),'tab:blue'),('R',16,slice(9,16),'tab:red')):
        a[0].plot(contact(S,s)[0],c=c,label=s+' contact (empty pattern removed)'); a[1].plot(1000*S[:,w],c=c); h=pos(S[:,A],s); q=pos(P[:,A],s); a[2].plot(h[:,0]-h[0,0],c=c,label=s+' x up the leg'); a[2].plot(q[:,0]-h[0,0],c=c,ls=':',lw=1); a[2].plot(h[:,2]-h[0,2],c=c,alpha=.35,label=s+' z')
    a[0].legend(fontsize=7); a[2].legend(fontsize=7); a[2].set_xticks(range(0,T,50)); [x.grid(alpha=.3) for x in a]; f.suptitle(r); f.tight_layout(); f.canvas.draw(); g=cv2.cvtColor(np.asarray(f.canvas.buffer_rgba()),cv2.COLOR_RGBA2BGR); plt.close(f)
    cv2.imwrite(str(OWN/f'out/sheets/{r}.jpg'),np.vstack([top,cv2.resize(g,(top.shape[1],int(g.shape[0]*top.shape[1]/g.shape[1])))]),[1,85])
