"""Exploratory AFTER looking at crops_*.jpg: does the opening hang lower on its right end? Navy sock body = blue clearly above red; top edge of the body per column. droop = top at the right end (last 3 columns of the body near the opening) - top in the middle. Start picture and close-12 (hands may hide it). -> rim.csv, rim_start_*.jpg"""
import cv2,numpy as np,pandas as pd; from pathlib import Path
H=Path(__file__).resolve().parent; O=H.parents[2]/'output/online'; d=pd.read_csv(H/'feats.csv'); d=d[d.src!='demo'].copy()
def body(im):
    f=cv2.GaussianBlur(im,(3,3),0).astype(int); m=((f[...,0]-f[...,2]>=5)&(f.mean(-1)<60)&(f.mean(-1)>16)).astype(np.uint8); m[:,:90]=0; m[:,215:]=0; m[150:]=0; m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); n,l,s,c=cv2.connectedComponentsWithStats(m); return l==1+int(np.argmax(s[1:,4]))
def rim(im):
    b=body(im); y,x=np.nonzero(b); y0=np.percentile(y,1); near=b[:int(y0)+22]; c=np.flatnonzero(near.sum(0)>2); top=np.array([np.flatnonzero(near[:,k])[0] for k in c]); xm=c[len(c)//2]; mid=np.median(top[len(c)//3:2*len(c)//3])
    e=np.flatnonzero(b[:int(y0)+40].sum(0)>2); r=e[-1]; tr=np.median([np.flatnonzero(b[:,k])[0] for k in range(r-3,r)]); tl=np.median([np.flatnonzero(b[:,k])[0] for k in range(e[0]+1,e[0]+4)]); return dict(mid=mid,right_x=r,droopR=tr-mid,droopL=tl-mid,width=r-e[0]),b
rows=[]
for r in d.itertuples():
    im=lambda t:cv2.imread(str(O/f'eval_m4r2bin_{r.run}/inputs/{int(max(t,0)):06d}.png')); o=dict(run=r.run,src=r.src,pos=r.pos,lab=r.lab)
    for k,t in(('s',5),('c',r.close-12)):
        try: q,b=rim(im(t)); o.update({f'{k}_{a}':v for a,v in q.items()})
        except Exception as e: print(r.run,k,repr(e))
    rows.append(o)
q=pd.DataFrame(rows); q['miss']=q.lab.isin(['empty','none']); q.to_csv(H/'rim.csv',index=False)
print(q.groupby(['src','pos','miss'])[['s_mid','s_droopR','s_droopL','s_width','s_right_x','c_mid','c_droopR','c_droopL','c_width']].mean().round(1).to_string()); z=q[(q.pos.isin([12.5,15]))]; print(z[['run','lab','s_droopR','s_droopL','s_width','c_droopR','c_droopL']].to_string())
def st(sel,name):
    I=[]
    for r in sel.itertuples():
        i=cv2.imread(str(O/f'eval_m4r2bin_{r.run}/inputs/000005.png')); _,b=rim(i); i=cv2.resize(cv2.convertScaleAbs(i[5:70,105:185],alpha=1.6,beta=25),None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC); j=cv2.resize(b[5:70,105:185].astype(np.uint8)*255,(240,195)); cv2.putText(i,r.run[-9:],(2,190),0,.5,(0,0,255) if r.lab in('empty','none') else (0,255,0),1); I.append(np.vstack([i,cv2.cvtColor(j,3 if False else cv2.COLOR_GRAY2BGR)]))
    return np.hstack(I[:8])
cv2.imwrite(str(H/'rim_start.jpg'),np.vstack([st(d[(d.src==a)&(d.pos==p)],a) for a,p in(('day',12.5),('eve',12.5),('day',15))]))
