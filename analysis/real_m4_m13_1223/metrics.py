from common import *
import sys;sys.path.insert(0,str(ROOT/'src'))
import cv2; from labels import L; from regrasp_reach_eval import demo_episodes,mark_closes,pose_axis
from scipy.stats import fisher_exact,mannwhitneyu,beta
C=pd.read_csv(OUT/'closes.csv')
def light(sp):
    for e in demo_episodes(ROOT/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb',sp): yield {**{k:e[k] for k in('src','name','pos')},'S':e['S'][:,:18].copy(),'im0':e['img'](0).copy()}
D=[e for s in('train','test','eval') for e in light(s)];mark_closes(D);proj=pose_axis(D)
LA,RA=list(range(7)),list(range(9,16));deg=np.rad2deg
lp={p:np.mean([deg(e['S'][e['Lc'],LA]) for e in D if e['src']=='demo_train' and e['pos']==p and e['Lc']>=0],0) for p in(5.,15.)};lax=lp[15.]-lp[5.];lproj=lambda q:(q-lp[5.])@lax/(lax@lax)
def opening(im):   # first dark row below the bright foot, median over the foot columns; same rule for demos and robot
    g=im.astype(float).mean(-1);ys=[]
    for x in range(125,150):
        c=g[:,x];b=np.flatnonzero(c[:110]>120)
        if len(b): 
            k=np.flatnonzero(c[b[0]:]<70)
            if len(k): ys.append(b[0]+k[0])
    return np.median(ys) if ys else np.nan
def hold(S,rc,n=120): return deg(S[rc:rc+n])
rows=[]
dem={p:[e for e in D if e['pos']==p and e['Rc']>=0 and e['Lc']>=0] for p in(5.,10.,15.)}
def pathdist(S,rc,pos,skip=None):   # RMS over 14 arm joints to the closest demo of the same position, aligned at the right close, steps 0..80
    a=hold(S,rc,81)[:,LA+RA];b=[]
    for e in dem[pos]:
        if e['name']==skip: continue
        q=hold(e['S'],e['Rc'],81)[:,LA+RA];n=min(len(a),len(q))
        if n>=60: b.append(np.sqrt(((a[:n]-q[:n])**2).mean()))
    return min(b),np.median(b)
for p in runs():
    m=meta(p);d=load(p);S=d[[f'observed_{i}' for i in range(18)]].to_numpy();A=deg(d[[f'predicted_{i}' for i in range(18)]].to_numpy()[:,LA+RA])
    c=C[C.run==p.name[5:]];l=c[(c.side=='L')&(c.n==1)];r=c[(c.side=='R')&(c.n==1)];lc=int(l.close.iloc[0]);rc=int(r.close.iloc[0]) if len(r) else -1
    dt=np.diff(d.image_monotonic_s);T0=min(len(S),350);J=np.diff(A[:T0],n=2,axis=0)
    im=cv2.cvtColor(cv2.imread(str(p/'inputs/000000.png')),cv2.COLOR_BGR2RGB)
    pd_=pathdist(S,rc,m['pos']) if rc>=0 and rc+60<len(S) else (np.nan,np.nan)
    rows.append(dict(run=p.name[5:],model=m['model'],cfg=m['cfg'],pos=m['pos'],open_y=opening(im),Lc=lc,Rc=rc,Lproj=lproj(deg(S[lc,LA])),Rproj=proj(deg(S[rc,RA])) if rc>=0 else np.nan,
      Rmax=max(proj(deg(S[t,RA])) for t in range(lc,min(len(S),lc+120))),near=pd_[0],med=pd_[1],acc=np.sqrt((J**2).mean()),step_max=np.abs(np.diff(A,axis=0)).max(),lag=np.sqrt(((A[:T0]-deg(S[:T0])[:,LA+RA])**2).mean()),n150=(dt>.15).sum(),dtmax=dt.max(),steps=len(d)))
r=pd.DataFrame(rows).merge(L,on='run');r.to_csv(OUT/'runs.csv',index=False,float_format='%.4g');pd.set_option('display.width',260,'display.max_columns',50,'display.max_colwidth',30)
print(r.drop(columns='note').round(2).to_string())
q=pd.DataFrame([dict(pos=e['pos'],open_y=opening(e['im0']),Lc=e['Lc'],Rc=e['Rc'],Lproj=lproj(deg(e['S'][e['Lc'],LA])),Rproj=proj(deg(e['S'][e['Rc'],RA])),near=pathdist(e['S'],e['Rc'],e['pos'],e['name'])[0]) for p in dem for e in dem[p] if e['Rc']+60<len(e['S'])])
print('DEMOS');print(q.groupby('pos').agg(['mean','std']).round(2).to_string());print(len(q))
print(r.groupby(['model','cfg','pos'])[['open_y','Lc','Rc','Lproj','Rproj','near']].mean().round(2).to_string());print(r.groupby(['model','pos'])[['open_y','Lc','Rc','Lproj','Rproj','near','acc','step_max','lag']].mean().round(3).to_string())
rng=np.random.default_rng(0)
def gain(x,y): return np.polyfit(x,y,1)[0]*10
def boot(x,y,n=4000):
    o=[]
    for _ in range(n):
        i=rng.integers(0,len(x),len(x))
        if len(set(x[i]))>1:o.append(gain(x[i],y[i]))
    return np.array(o)
for name,g in [('demo',q)]+[(k,v) for k,v in r.groupby('model')]+[(' '.join(k),v) for k,v in r.groupby(['model','cfg'])]:
    for col in('Rproj','Lproj'):
        gg=g.dropna(subset=[col]);b=boot(gg.pos.to_numpy(),gg[col].to_numpy());h=gg.dropna(subset=['open_y']);dy=np.polyfit(h.open_y,h[col],1)[0]
        print(f"{name:10s} {col} n={len(gg)} gain {gain(gg.pos,gg[col]):.2f} [{np.percentile(b,2.5):.2f},{np.percentile(b,97.5):.2f}] per px {dy:.4f}")
def cp(k,n): return (beta.ppf(.025,k,n-k+1) if k else 0, beta.ppf(.975,k+1,n-k) if k<n else 1)
def cmp(t,f):
    a,b=[r[(r.model==m)] for m in('m4','m13')]
    for c in('r2','plain','all'):
        x,y=[z if c=='all' else z[z.cfg==c] for z in(a,b)];k=[f(z) for z in(x,y)];n=[len(x),len(y)]
        print(f"{t:22s} {c:6s} m4 {k[0]}/{n[0]} [{cp(k[0],n[0])[0]:.2f},{cp(k[0],n[0])[1]:.2f}]  m13 {k[1]}/{n[1]} [{cp(k[1],n[1])[0]:.2f},{cp(k[1],n[1])[1]:.2f}]  Fisher p={fisher_exact([[k[0],n[0]-k[0]],[k[1],n[1]-k[1]]])[1]:.3f}")
cmp('dressed',lambda z:int((z.dressed=='yes').sum()));cmp('L1 miss',lambda z:int((z.L1=='miss').sum()));cmp('R1 miss/none',lambda z:int(z.R1.isin(['miss','none']).sum()));cmp('both hold',lambda z:int((z.L1.isin(['firm','shallow'])&(z.R1.isin(['firm','shallow']))).sum()))
print(r.assign(ok=r.dressed=='yes').pivot_table(index=['model','cfg'],columns='pos',values='ok',aggfunc=['sum','count']).to_string())
z=r[(r.model=='m13')&(r.cfg=='r2')];print('without 5cm_02',(z[z.run!='m13r2bin_normal_5cm_02'].dressed=='yes').sum(),len(z)-1)
z=z.assign(rate=100*z.n150/z.steps);print(z.groupby('dressed')[['n150','rate','dtmax']].median());zz=r[r.model=='m13'];zz=zz.assign(rate=100*zz.n150/zz.steps);print('delay rate, dressed vs not p',mannwhitneyu(zz[zz.dressed=='yes'].rate,zz[zz.dressed!='yes'].rate)[1],zz.groupby(zz.dressed=='yes').rate.median().to_dict())
for v in('near','acc','lag','step_max'): 
    x,y=[r[(r.model==m)][v].dropna() for m in('m4','m13')];print(v,x.median(),y.median(),'p',mannwhitneyu(x,y)[1])
o=r[(r.L1=='firm')&(r.R1=='firm')];print('both firm near demo',o.groupby(['model','pos']).near.agg(['mean','count']).round(2))
