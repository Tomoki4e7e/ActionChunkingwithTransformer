from opening import *
def scene_mask(im):
    f=cv2.GaussianBlur(im,(3,3),0).astype(int); m=f.mean(-1); H,W_=m.shape
    navy=((f[...,0]-f[...,2]>=2)&(m>5)&(m<85)).astype(np.uint8); navy[:, :92]=0; navy[:,195:]=0; navy[150:]=0
    navy=cv2.morphologyEx(cv2.morphologyEx(navy,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)),cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)); n,l,s,_=cv2.connectedComponentsWithStats(navy)
    if n<2: return None
    sock=(l==1+s[1:,4].argmax()).astype(np.uint8); cs,_=cv2.findContours(sock,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); sock=cv2.drawContours(sock.copy(),cs,-1,1,-1)>0; o=opening(im)
    leg=np.zeros_like(sock)
    if o is not None:
        br=((m>95)&(f.max(-1)-f.min(-1)<60)); yb=int(max(o[1],o[3]))+3; pts=np.array([[o[0]-6,0],[o[2]+4,0],[o[2]+4,yb],[o[0]-4,yb]],np.int32)
        top=cv2.morphologyEx(br.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,9),np.uint8)); n,l,s,_=cv2.connectedComponentsWithStats(top); ids=[k for k in range(1,n) if s[k][1]<=1 and 105<=s[k][0]+s[k][2]/2<=195 and s[k][2]>=15]
        if ids: leg=(l==max(ids,key=lambda k:s[k][4])); leg[yb+2:]=0
    return cv2.dilate((sock|leg).astype(np.uint8),np.ones((3,3),np.uint8))>0
def shift(im,dx,dy):
    m=scene_mask(im)
    if m is None: return None
    bg=cv2.inpaint(im,cv2.dilate(m.astype(np.uint8),np.ones((5,5),np.uint8)),5,cv2.INPAINT_TELEA); M=np.float32([[1,0,dx],[0,1,dy]])
    s=cv2.warpAffine(im,M,(320,240),borderMode=cv2.BORDER_REPLICATE); mm=cv2.warpAffine(m.astype(np.uint8),M,(320,240),borderMode=cv2.BORDER_REPLICATE)>0; a=cv2.GaussianBlur(mm.astype(np.float32),(3,3),0)[...,None]
    return (s*a+bg*(1-a)).astype(np.uint8)
if __name__=='__main__':
    T=[]
    for r,t in (('m4r2bin_normal_10cm_01',142),('m13r2bin_normal_15cm_04',665),('m13r2bin_normal_10cm_05',319),('m4r2bin_normal_5cm_01',176)):
        im=rd(r,t); T.append(np.hstack([cv2.resize(v[0:130,60:250],None,fx=2,fy=2) for v in (im,shift(im,12,0),shift(im,-12,0),shift(im,0,10))]))
    cv2.imwrite(str(ME/'edit_check.jpg'),np.vstack(T))
