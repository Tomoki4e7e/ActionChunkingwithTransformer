"""Opening = where the white leg ends in the dark sock. Leg = bright low-saturation component touching the top of the image. (xl,y l),(xr,yr) = ends of that edge on the sock, centre."""
from events import *; import cv2
def opening(im):          # BGR 240x320
    f=cv2.GaussianBlur(im,(3,3),0).astype(int); m=f.mean(-1); br=((m>95)&(f.max(-1)-f.min(-1)<60)).astype(np.uint8); br[70:]=0; br[:,:95]=0; br[:,205:]=0
    br=cv2.morphologyEx(br,cv2.MORPH_OPEN,np.ones((5,9),np.uint8)); n,l,s,c=cv2.connectedComponentsWithStats(br); best=None
    for k in range(1,n):
        x,y,w,h,a=s[k]
        if y>1 or w<15 or a<60 or not 105<=x+w/2<=195: continue
        if best is None or a>s[best][4]: best=k
    if best is None: return None
    g=l==best; cols=np.flatnonzero(g.sum(0)>0); bot=np.array([np.flatnonzero(g[:,x])[-1] for x in cols]); dark=np.array([m[min(b+3,239):b+9,x].mean()<70 for b,x in zip(bot,cols)])
    if dark.sum()<12: return None
    X,Y=cols[dark],bot[dark]; yy=np.median(Y); ok=np.abs(Y-yy)<12; X,Y=X[ok],Y[ok]; p=np.polyfit(X,Y,1); xl,xr=X.min(),X.max(); return np.array([xl,np.polyval(p,xl),xr,np.polyval(p,xr)])
rd=lambda r,t:cv2.imread(str(ONLINE/f'eval_{r}/inputs/{t:06d}.png'))
if __name__=='__main__':
    u=pd.read_csv(ME/'label_frames.csv'); X0,X1,Y0,Y1=70,230,0,110; Z=2.45; T=[]; O=[]
    for r in u.itertuples():
        im=rd(r.run,r.t); o=opening(im); O.append(o if o is not None else [np.nan]*4); v=cv2.resize(cv2.convertScaleAbs(im[Y0:Y1,X0:X1],alpha=1.6,beta=15),None,fx=Z,fy=Z)
        if o is not None:
            q=((o.reshape(2,2)-[X0,Y0])*Z).astype(int); cv2.line(v,tuple(map(int,q[0])),tuple(map(int,q[1])),(0,255,255),2)
        cv2.putText(v,f'#{r.id} t{r.t} '+('' if o is None else f'{(o[0]+o[2])/2:.0f},{(o[1]+o[3])/2:.0f}'),(3,264),0,.5,(0,0,255),1); T.append(v)
    while len(T)%20: T.append(T[0]*0)
    for k in range(0,len(T),20): cv2.imwrite(str(ME/f'label/d{k//20}.jpg'),np.vstack([np.hstack(T[k+i:k+i+4]) for i in range(0,20,4)]))
    d=pd.DataFrame(O,columns=['xl','yl','xr','yr']); pd.concat([u,d],axis=1).to_csv(ME/'opening_auto.csv',index=False); print(d.isna().any(axis=1).sum(),'missing',u.id[d.isna().any(axis=1)].tolist())
