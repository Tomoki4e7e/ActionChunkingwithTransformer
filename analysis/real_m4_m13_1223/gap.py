"""Left hand vs sock opening in the image at the first left close (runs at 10/15 cm).
Sock: first frame, navy pixels (blue - red) -> left end of the opening band (x, y). Hand: template match of the left hand (crop of one reference frame) at the
last frame before the gripper starts closing. gap = hand x + const - sock left x: larger = hand further over the sock. -> out/gap.csv, out/zoom/gap_check.jpg"""
from common import *
import cv2
from scipy.stats import mannwhitneyu as mw,spearmanr
R=pd.read_csv(OUT/'runs.csv');R=R[R.pos>=10].reset_index(drop=True)
rd=lambda r,t:cv2.imread(str(ONLINE/f'eval_{r}'/'inputs'/f'{t:06d}.png'))
fit=np.load(ROOT/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb/scene_shift_fit.npz')
def sock(im):
    f=cv2.GaussianBlur(im,(3,3),0).astype(int);m=((f[...,0]-f[...,2]>=3)&(f.mean(-1)<75)&(f.mean(-1)>12)).astype(np.uint8)
    m[:, :95]=0;m[:,185:]=0;m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3)));n,l,s,_=cv2.connectedComponentsWithStats(m);k=1+s[1:,4].argmax();m=l==k
    rows=np.flatnonzero(m.sum(1)>25);y=rows[0];L=[np.flatnonzero(m[q])[0] for q in range(y+3,y+14)];return y,np.median(L),m
ref=('m4r2bin_normal_10cm_02',None);rows=[];tiles=[]
def onset(r,lc):
    w=pd.read_csv(ONLINE/f'eval_{r}'/'inference.csv',usecols=['observed_7'])['observed_7'].to_numpy();return [t for t in range(lc-15,lc) if w[t]>.047][-1]
o0=onset(ref[0],109);T=rd(ref[0],o0)[20:82,55:100]
for r in R.itertuples():
    y,x,m=sock(rd(r.run,0));o=onset(r.run,r.Lc);im=rd(r.run,o);out=[]
    for t in(o-10,o,o+6):
        q=cv2.matchTemplate(rd(r.run,t),T,cv2.TM_CCOEFF_NORMED);q=q[:60,20:90];sc=q.max();j,i=np.unravel_index(q.argmax(),q.shape);out.append((i+20,j,sc))
    q=np.pi/180*0+pd.read_csv(ONLINE/f'eval_{r.run}'/'inference.csv',usecols=[f'observed_{i}' for i in range(7)]).to_numpy()[o]
    p=fit['J_left']@q+fit['b_left'] if 'J_left' in fit else (np.nan,np.nan)
    rows.append(dict(run=r.run,model=r.model,cfg=r.cfg,pos=r.pos,L1=r.L1,sock_x=x,sock_y=y,hx=out[1][0],hy=out[1][1],score=out[1][2],dx10=out[1][0]-out[0][0],dy10=out[1][1]-out[0][1],after=out[2][0]-out[1][0],fx=p[0],fy=p[1]))
    c=im.copy();cv2.line(c,(int(x),int(y)-6),(int(x),int(y)+20),(0,255,255),1);cv2.rectangle(c,(out[1][0],out[1][1]),(out[1][0]+45,out[1][1]+62),(0,255,0),1);c=cv2.convertScaleAbs(c[0:110,50:200],alpha=1.5,beta=10);c=cv2.resize(c,None,fx=2.4,fy=2.4);cv2.putText(c,f'{r.run[:18].replace("bin_normal","")}{r.run[-7:]} {r.L1}',(3,255),0,.45,(255,255,0),1);tiles.append(c)
while len(tiles)%6:tiles.append(tiles[0]*0)
cv2.imwrite(str(OUT/'zoom/gap_check.jpg'),np.vstack([np.hstack(tiles[i:i+6]) for i in range(0,len(tiles),6)]))
d=pd.DataFrame(rows);d['gx']=d.hx-d.sock_x;d['gy']=d.hy-d.sock_y;d['fgx']=d.fx-d.sock_x;d['fgy']=d.fy-d.sock_y;d.to_csv(OUT/'gap.csv',index=False,float_format='%.3g')
pd.set_option('display.width',230);print(d.round(1).to_string());d['g']=d.model+np.where(d.L1=='miss',' miss',' ok')
v=['sock_x','sock_y','gx','gy','fgx','fgy','dx10','dy10'];print(d.groupby(['pos','g'])[v].agg('mean').round(1).to_string())
for p,z in d.groupby('pos'):
    for a,b in(('m13 miss','m13 ok'),('m13 miss','m4 ok'),('m13 ok','m4 ok')):print(p,a,'vs',b,{c:round(mw(z[z.g==a][c],z[z.g==b][c])[1],3) for c in v})
print('drift by trial order',{c:spearmanr(range(len(d[d.pos==p])),d[d.pos==p][c]) for p in(10.,15.) for c in('sock_x','sock_y')})
