"""Look at generated samples + check of the targets -> out/samples_*.jpg, samples.txt"""
from lib import *
from scene_shift_near import NearSceneShift,NearShiftConfig
N=NearSceneShift(NearShiftConfig(p=1.),DATA); r=np.random.default_rng(1); rs=np.random.RandomState(1); np.random.seed(1); L=[]; T=[]; E=[]; F=[]; q=list(episodes('train')); st=[]
for e in q:
    S=e['S']; n=len(S)
    for t in range(0,n-1,3):
        p=N.plan(S,t,rs)
        if p is None: continue
        d,h,m=p; sw=N.swing; o,x=N.relabel(S[t],S[t+1:t+51],d,h,m); D=N.delay(d,m['onset']); a=min(m['onset'],key=m['onset'].get); s='L' if a=='left' else 'R'; k=m['onset'][a]+D
        if k<=len(x):
            want=px(s,S[t+m['onset'][a]])+d; got=px(s,x[k-1]); w=x[:,W[s]]; first=int(np.argmax(w<.0495))+1 if (w<.0495).any() else 99
            z=np.r_[S[t][None,ARM[s]],x[:,ARM[s]]]; E.append(dict(lead=m['onset'][a],D=D,err=np.hypot(*(got-want)),early=w[:max(k-1,1)].min()<.045,step=np.rad2deg(np.sqrt((np.diff(z,axis=0)**2).mean(1))).max(),px=np.linalg.norm(np.diff(px(s,np.r_[S[t][None],x][:k+1]),axis=0),axis=1).mean(),near=bool(m['neutral'])))
        F.append((e['i'],t,d,h,m,sw,a,k))
E=pd.DataFrame(E); L.append(f'samples {len(F)}, first arrival inside the chunk {len(E)}; planned hand at the delayed closing start vs shifted point: max error {E.err.max():.3f} px; gripper below 45 mm before arrival {E.early.mean():.2%}; delayed {(E.D>0).mean():.0%}')
L.append(E.groupby(pd.cut(E.lead,[0,3,8,15,30,60]),observed=True).agg(n=('D','size'),delay=('D','median'),delay_max=('D','max'),pxstep=('px','median'),px95=('px',lambda v:v.quantile(.95)),deg_step=('step','median'),deg95=('step',lambda v:v.quantile(.95))).round(2).to_string())
print('\n'.join(L)); (OUT/'samples.txt').write_text('\n'.join(L))
near=[f for f in F if f[4]['neutral']]; far=[f for f in F if not f[4]['neutral']]; near=[near[i] for i in r.permutation(len(near))[:20]]; far=[far[i] for i in r.permutation(len(far))[:8]]; ho=[f for f in F if f[4]['neutral'] and f[3]]; near=near[:14]+[ho[i] for i in r.permutation(len(ho))[:6]]
for i,t,d,h,m,sw,a,k in near+far:
    e=q[i]; im=np.ascontiguousarray(e['img'](t)); N.swing=sw; o,x=N.relabel(e['S'][t],e['S'][t+1:t+51],d,h,m); im2,_=N.edit(im,e['masks'](t),d,h); s='L' if a=='left' else 'R'; v=[]
    for j,(g,to) in enumerate(((im,px(s,e['S'][t+m['onset'][a]])),(im2,px(s,x[min(k,len(x))-1])))):
        g=cv2.resize(g[:150,50:270,::-1],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC); f=lambda p:(int((p[0]-50)*2),int(p[1]*2)); cv2.circle(g,f(px(s,e['S'][t])),4,(255,120,0),-1); cv2.circle(g,f(to),7,(0,0,255),2); cv2.putText(g,(f'{a} start {m["onset"][a]}' if not j else f'd {d[0]:+.0f},{d[1]:+.0f} {"swing" if sw else "rigid"} hold {h} close start {k}'),(4,292),0,.5,(0,0,255),1); v.append(g)
    T.append(np.hstack(v))
for n in range(0,len(T),14): B=T[n:n+14]; cv2.imwrite(str(OUT/f'samples_{n//14}.jpg'),np.hstack([np.vstack(B[:7]),np.vstack(B[7:])]),[1,88])
