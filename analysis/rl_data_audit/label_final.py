"""Enlarged top part (x 60-240, y 0-90) of frame 0 | 60 % of the run | last frame for ids given as prefix range: python label_final.py A 1 15 -> out/label_sheets/final_<..>.jpg"""
import sys; from label_sheets import *
p,a,b=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); K=pd.read_csv(KEY).set_index('id').run; l=pd.read_csv(ME/'out/labels.csv').set_index('run'); rows=[]
for i in range(a,b+1):
    r=K.get(f'{p}{i:02d}')
    if r is None: continue
    T=int(l.steps[r]); q=[cv2.resize(cv2.imread(str(ON/r/'inputs'/f'{k:06d}.png'))[:90,60:240],None,fx=1.4,fy=1.4,interpolation=cv2.INTER_CUBIC) for k in (0,int(.6*T),T-1)]; q=np.hstack(q); cv2.putText(q,f'{p}{i:02d}',(3,14),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1); rows.append(q)
while len(rows)%2: rows.append(np.zeros_like(rows[0]))
cv2.imwrite(str(OUT/f'final_{p}{a:02d}.jpg'),np.vstack([np.hstack([rows[i],np.zeros((rows[i].shape[0],10,3),np.uint8),rows[i+1]]) for i in range(0,len(rows),2)]),[1,90])
