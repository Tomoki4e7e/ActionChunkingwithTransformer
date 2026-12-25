from events import *; import cv2
u=pd.read_csv(ME/'label_frames.csv'); X0,X1,Y0,Y1=20,260,0,170; Z=2.17; T=[]
for r in u.itertuples():
    im=cv2.imread(str(ONLINE/f'eval_{r.run}/inputs/{r.t:06d}.png'))[Y0:Y1,X0:X1]; im=cv2.resize(cv2.convertScaleAbs(im,alpha=1.4,beta=12),None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC)
    for x in range(40,260,20): cv2.line(im,(int((x-X0)*Z),0),(int((x-X0)*Z),5 if x%40 else 368),(90,200,90),1); x%40 or cv2.putText(im,str(x),(int((x-X0)*Z)+2,364),0,.4,(0,255,0),1)
    for y in range(20,170,20): cv2.line(im,(0,int(y*Z)),(5 if y%40 else 520,int(y*Z)),(90,200,90),1); y%40 or cv2.putText(im,str(y),(2,int(y*Z)-2),0,.4,(0,255,0),1)
    cv2.putText(im,f'#{r.id} {r.run.replace("bin_normal","")} t{r.t}',(40,14),0,.45,(0,255,255),1); T.append(im)
while len(T)%9: T.append(T[0]*0)
for k in range(0,len(T),9): cv2.imwrite(str(ME/f'label/s{k//9:02d}.jpg'),np.vstack([np.hstack(T[k+i:k+i+3]) for i in (0,3,6)]),[cv2.IMWRITE_JPEG_QUALITY,88])
print(len(T)//9)
