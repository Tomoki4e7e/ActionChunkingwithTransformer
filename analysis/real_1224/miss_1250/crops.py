"""Right hand and opening before / at / after the first right close; rows: close-12, close-4, close+3, close+8. Red = missed. -> crops_<set>.jpg"""
import cv2,numpy as np,pandas as pd; from pathlib import Path
H=Path(__file__).resolve().parent; O=H.parents[2]/'output/online'; d=pd.read_csv(H/'feats.csv').set_index('run')
for k,q in {'day125':d[(d.src=='day')&(d.pos==12.5)],'eve125':d[(d.src=='eve')&(d.pos==12.5)],'day15':d[(d.src=='day')&(d.pos==15)]}.items():
    c=[]
    for r,v in q.iterrows():
        col=[]
        for dt in(-12,-4,3,8):
            i=cv2.imread(str(O/f'eval_m4r2bin_{r}/inputs/{int(v.close)+dt:06d}.png'))[5:65,110:190]; i=cv2.resize(cv2.convertScaleAbs(i,alpha=1.5,beta=20),None,fx=2.5,fy=2.5,interpolation=cv2.INTER_CUBIC); col.append(i)
        cv2.putText(col[0],r[-9:],(2,14),0,.5,(0,0,255) if v.lab in('empty','none') else (0,255,0),1); c.append(np.vstack(col))
    cv2.imwrite(str(H/f'crops_{k}.jpg'),np.hstack(c))
