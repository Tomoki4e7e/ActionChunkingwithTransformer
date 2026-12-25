"""One row per run (50 of the day, 12 of the evening) and demo: start picture (mean of frames 0-9), start joints, touch baseline, torque, timing, sock before the first right close, pose at it. Read-only on logs. -> feats.csv
Static-camera check: phase correlation of floor/base patches against 12.5cm_01."""
import sys; from pathlib import Path
H=Path(__file__).resolve().parent; sys.path[:0]=[str(H.parent/'regrasp')]
import table; from table import *; import re
O=R/'output/online'; cc=[f'observed_{i}' for i in range(216)]; rows=[]; STAT={'base':(slice(180,240),slice(70,190)),'floor':(slice(150,235),slice(225,318)),'cable':(slice(120,230),slice(0,60))}; REF={}
def feat(src,name,pos,S,img,ti=None):
    o0=[img(t) for t in range(0,10,3)]; m=np.mean(o0,0); g=m.mean(-1).astype(np.float32); f=dict(src=src,run=name,pos=pos)
    for k,(a,b) in STAT.items():
        p=g[a,b]; w=cv2.createHanningWindow(p.shape[::-1],cv2.CV_32F); hp=lambda x:x-cv2.GaussianBlur(x,(0,0),8)
        if k not in REF: REF[k]=p
        (dx,dy),r=cv2.phaseCorrelate(hp(REF[k]),hp(p),w); f.update({f'cam_{k}_dx':dx,f'cam_{k}_dy':dy,f'cam_{k}_r':r})
    fl=m[190:235,240:315].mean((0,1)); f.update(floor_b=fl[0],floor_g=fl[1],floor_r=fl[2],img_mean=m.mean())
    o=np.array([x if (x:=opening(i)) is not None else [np.nan]*4 for i in o0]); o=np.nanmedian(o,0); f.update(s_xl=o[0],s_yl=o[1],s_xr=o[2],s_yr=o[3],s_w=o[2]-o[0],s_tilt=o[3]-o[1])
    d=((m.max(-1)<75)&(m[...,0]>=m[...,2]-8)).astype(np.uint8); d[:20]=0; d[150:]=0; d[:,:95]=0; d[:,215:]=0; d=cv2.morphologyEx(d,cv2.MORPH_OPEN,np.ones((7,7),np.uint8)); n,l,s,c=cv2.connectedComponentsWithStats(d)
    if n>1:
        k=1+int(np.argmax(s[1:,4])); q=l==k; y,x=np.nonzero(q); f.update(sock_area=q.sum(),sock_cx=x.mean(),sock_toe_y=np.percentile(y,99.5),sock_toe_x=x[y>np.percentile(y,95)].mean(),sock_w=np.median([np.ptp(x[y==v])+1 for v in range(int(np.percentile(y,20)),int(np.percentile(y,80)))]))
    for i in range(7): f[f'jL{i+1}']=np.rad2deg(S[:3,i].mean()); f[f'jR{i+1}']=np.rad2deg(S[:3,9+i].mean())
    for s in 'LR': C=S[:5,TAC[s]].mean(0); f[f'tac0_{s}']=np.linalg.norm(C); f[f'tacmean_{s}']=C.mean(); f[f'tq0_{s}']=np.linalg.norm(S[:5,TQ[s]].mean(0)); f[f'tq06_{s}']=S[:5,TQ[s]][:,5].mean()
    q=closes(S,'R'); ql=closes(S,'L')
    if ti is not None: x=np.diff(ti); f.update(dt=np.median(x),dt95=np.percentile(x[:150],95))
    if ql: f.update(closeL=ql[0][0],labL=ql[0][3])
    if q:
        t=q[0][0]; f.update(close=t,lab=q[0][3],norm=q[0][4]); p=pos_(S[t],'R'); f.update(x=p[0],y=p[1],z=p[2]); B=fk.base('R',S[t,ARM['R']])[0]; f.update(ax=B[0,0],ay=B[1,0],az=B[2,0])
        if ql: pl=pos_(S[ql[0][0]],'L'); f.update(Lx=pl[0],Ly=pl[1],Lz=pl[2]); pn=pos_(S[t],'L'); f.update(Lxn=pn[0],Lyn=pn[1],Lzn=pn[2])
        o=[v for i in range(max(t-8,0),max(t-3,1)) if (v:=opening(img(i))) is not None]; h=px('R',S[t]); f.update(hx=h[0],hy=h[1])
        if o: o=np.median(o,0); f.update(c_xl=o[0],c_yl=o[1],c_xr=o[2],c_yr=o[3],c_w=o[2]-o[0],c_tilt=o[3]-o[1],relx=h[0]-o[2],rely=h[1]-o[3])
        C=S[:,TAC['R']]-S[:5,TAC['R']].mean(0); f['pre']=np.linalg.norm(C[max(t-4,0):t].mean(0))
        for b in(30,15): p=pos_(S[max(t-b,0)],'R'); f.update({f'x-{b}':p[0],f'y-{b}':p[1],f'z-{b}':p[2]})
    rows.append(f)
def pos_(S,s): B=fk.base(s,S[ARM[s]])[0]; return 1000*(B[:3,:3]@np.array([.181,0,-.04])+B[:3,3])
from ens import ORDER
for n in ORDER:
    p=O/f'eval_m4r2bin_{n}'; d=pd.read_csv(p/'inference.csv',usecols=cc+['image_monotonic_s']); feat('eve' if 'avg' in n else 'day',n,float(re.search(r'([0-9.]+)cm',n).group(1)),d[cc].to_numpy(float),lambda t,p=p:cv2.imread(str(p/'inputs'/f'{t:06d}.png')),d.image_monotonic_s.to_numpy())
for sp in('train','test','eval'):
    for e in demo_episodes(R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb',sp): feat('demo',sp+'_'+e['name'],e['pos'],np.asarray(e['S'],float),lambda t,e=e:cv2.cvtColor(np.asarray(e['img'](t)),cv2.COLOR_RGB2BGR))
pd.DataFrame(rows).to_csv(H/'feats.csv',index=False,float_format='%.6g')
