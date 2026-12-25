"""How many mm is 1 px of the 320 x 240 image near the closing position? -> out/px_mm.txt. CPU only."""
import sys; from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1])); from common import *
sys.path[:0]=[str(R/'analysis/regrasp_attention'),str(R/'analysis/miss_cause')]
from opening import opening; import geometry as G; from diagnose import closes
L=[]
def pr(x): print(x); L.append(str(x))
rows=[]; gap=[]; FKR=[]
for e in episodes('train'):
    S=e['S'].astype(float); pos=float(e['name'].split('_sock_')[1].split('cm')[0]); o=opening(e['img'](0)[:,:,::-1].copy())
    if o is not None: rows.append(('demo',pos,(o[0]+o[2])/2,(o[1]+o[3])/2,o[2]-o[0]))
    for s in 'LR':
        q=closes(S,s)
        if not q: continue
        k=q[0][0]; FKR.append((s,S[max(k-12,0)],S[k])); t=max(k-25,0); m=e['masks'](t)['gripper'].copy()
        if S[t,W[s]]<.049: continue
        m[:, 160:]=False if s=='L' else m[:,160:]; 
        if s=='R': m[:,:160]=False
        n,lab,st,ce=cv2.connectedComponentsWithStats(m.astype(np.uint8)); big=[i for i in range(1,n) if st[i,4]>60]
        xs=np.flatnonzero(m.any(0))
        if not len(xs): continue
        cols=range(xs.max()-12,xs.max()-3) if s=='L' else range(xs.min()+4,xs.min()+13); g=[]
        for c in cols:
            y=np.flatnonzero(m[:,c]); j=np.diff(y)
            if len(j) and j.max()>5: g.append(j.max()-1)
        if len(g)>=4: gap.append((s,np.median(g)))
l=pd.read_csv(AUD/'labels.csv'); 
for r in l[l.j6&~l.staged].run:
    o=opening(real_img(r,0)); p=float(__import__('re').search(r'_([\d.]+)cm',r).group(1))
    if o is not None: rows.append(('robot',p,(o[0]+o[2])/2,(o[1]+o[3])/2,o[2]-o[0]))
d=pd.DataFrame(rows,columns=['src','pos','x','y','wid'])
for s,g in d.groupby('src'):
    m=g.groupby('pos')[['x','y','wid']].mean(); a=np.polyfit(g.pos,g.y,1)[0]; pr(f'(a) {s}: opening centre by position '+' '.join(f'{p:g}: x{v.x:.0f} y{v.y:.0f} width {v.wid:.0f};' for p,v in m.iterrows())+f' slope {a:.2f} px/cm = {10/abs(a):.1f} mm/px (if the label cm is distance along the leg); by step '+' '.join(f'{p0:g}-{p1:g}: {10*(p1-p0)/abs(m.y[p1]-m.y[p0]):.1f}' for p0,p1 in zip(m.index,m.index[1:])))
gp=pd.DataFrame(gap,columns=['s','g'])
for s,g in gp.groupby('s'): pr(f'(c) {s}: inner gap of the open gripper {g.g.median():.1f} px [{g.g.quantile(.25):.0f}, {g.g.quantile(.75):.0f}] (n {len(g)}); if 50 mm: {50/g.g.median():.2f} mm/px')
np.save(OUT/'fkr.npy',np.array([(0 if s=='L' else 1,*a[:18],*b[:18]) for s,a,b in FKR])); (OUT/'px_mm.txt').write_text('\n'.join(L))
z=np.load(OUT/'fkr.npy'); fk=G.FK('v5')
for i,s in enumerate('LR'):
    q=z[z[:,0]==i]; c=q[:,19:]; a=q[:,1:19]; X=1e3*fk.point(s,c[:,ARM[s]],.02); Xa=1e3*fk.point(s,a[:,ARM[s]],.02); u=px(s,c); ua=px(s,a)
    P=np.r_[X,Xa]; U=np.r_[u,ua]; M=np.linalg.lstsq(np.c_[P,np.ones(len(P))],U,rcond=None)[0][:3].T; res=(U-np.c_[P,np.ones(len(P))]@np.linalg.lstsq(np.c_[P,np.ones(len(P))],U,rcond=None)[0]).std(0)
    A=np.linalg.lstsq(np.c_[U,np.ones(len(U))],P,rcond=None)[0][:2]
    pr(f'(b) {s}: image-plane scale (px = M X) lateral {1/np.linalg.norm(M[0]):.2f}, vertical {1/np.linalg.norm(M[1]):.2f} mm/px (residual {res.round(1)} px); real hand path per px incl. depth, lateral {np.linalg.norm(A[0]):.2f}, vertical {np.linalg.norm(A[1]):.2f}; last 12 steps, travelled mm per px median {np.median(np.linalg.norm(X-Xa,axis=1)/np.maximum(np.linalg.norm(u-ua,axis=1),1)):.1f}')
    for ax,nm in ((0,'lateral'),(1,'vertical')):
        r=[]
        for sh in (6.,12.):
            d=np.zeros(2); d[ax]=sh; X2=1e3*fk.point(s,c[:,ARM[s]]+(K[s]@d),.02); r.append(np.median(np.linalg.norm(X2-X,axis=1))/sh)
        pr(f'    joint map K used by the augmentation: {nm} {r[0]:.1f} mm/px at 6 px, {r[1]:.1f} at 12 px')
(OUT/'px_mm.txt').write_text('\n'.join(L))
