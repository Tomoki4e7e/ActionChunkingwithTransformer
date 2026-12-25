"""E: frozen ④ backbone + small head -> image move of the free hand until its close; does corrective augmentation give following that holds on real images? -> out/probe.txt, probe_*.csv"""
from common import *
import torch,torch.nn as nn; torch.set_num_threads(4)
sys.path.insert(0,str(R/'analysis/regrasp_attention')); from opening import opening
from regrasp_reach_eval import Planner
from scene_shift import SceneShift,SceneShiftConfig
from diagnose import closes
P=Planner(CK,'cuda'); N=P.model
while not hasattr(N,'backbones'): N=N.model
SS=SceneShift(SceneShiftConfig(),DATA); r0=np.random.default_rng(0); L=[]; AR=np.r_[0:7,9:16]
def pr(x): print(x,flush=True); L.append(str(x))
def crop(im,s,x):
    h=px(s,x)+[18 if s=='L' else -18,-6]; M=np.float32([[320/112,0,160-h[0]*320/112],[0,240/84,120-h[1]*240/84]]); return cv2.warpAffine(im,M,(320,240),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def feats(I):
    o=[]
    for a in range(0,len(I),64):
        with torch.inference_mode(): o.append(N.backbones[0](P.model.image_input(torch.from_numpy(np.stack(I[a:a+64])).permute(0,3,1,2).float().div(255).cuda()[:,None])[:,0])[0][0].half())
    return torch.cat(o)
class Set:
    def __init__(z): z.m=[];z.x=[];z.I=[];z.C=[];z.fw=[];z.fc=[]
    def add(z,im,x,s,goal,**m):
        im=np.ascontiguousarray(im); z.I.append(im); z.C.append(crop(im,s,x)); z.x.append(np.r_[x[AR],s=='L']); h=px(s,x); z.m.append(dict(m,side=s,hx=h[0],hy=h[1],tx=goal[0]-h[0],ty=goal[1]-h[1]))
        if len(z.I)>=512: z.flush()
    def flush(z):
        if z.I: z.fw.append(feats(z.I)); z.fc.append(feats(z.C)); z.I=[];z.C=[]
    def done(z): z.flush(); z.fw=torch.cat(z.fw); z.fc=torch.cat(z.fc); z.m=pd.DataFrame(z.m); z.x=torch.tensor(np.array(z.x),dtype=torch.float32).cuda(); z.y=torch.tensor(z.m[['tx','ty']].values,dtype=torch.float32).cuda(); return z
def shifted(e,t,s,d):
    x=e['S'][t]; hold=[a for a,g in (('left',7),('right',16)) if x[g]<SS.threshold and a!=SD[s]]; y,_=SS.relabel(x,np.zeros((1,216),np.float32),d,hold,{}); return SS.edit(np.ascontiguousarray(e['img'](t)),e['masks'](t),d,hold)[0],y
tr=Set(); va=Set(); re_=Set(); ro=Set(); SH=[(0,12),(0,-12),(8,0),(-8,0)]
for e in episodes('train'):
    for s in 'LR':
        q=next((a for a in closes(e['S'].astype(float),s) if a[2]=='grasp'),None)
        if q is None: continue
        g=px(s,e['S'][q[0]])
        for l in (0,1,2,3,5,7,10,14,20,30):
            if q[0]-l<0: continue
            tr.add(e['img'](q[0]-l),e['S'][q[0]-l],s,g,ep=e['name'],lead=l,sh=0)
            for _ in range(2): d=np.array([r0.uniform(-12,12),r0.uniform(-23,23)]); im,x=shifted(e,q[0]-l,s,d); tr.add(im,x,s,g+d,ep=e['name'],lead=l,sh=1)
for sp in ('test','eval'):
    for e in episodes(sp):
        for s in 'LR':
            q=closes(e['S'].astype(float),s)
            if q and q[0][2]=='grasp':
                k=q[0][0]; g=px(s,e['S'][k])
                for l in (1,3,5,10,20,30):
                    if k-l<0: continue
                    va.add(e['img'](k-l),e['S'][k-l],s,g,ep=e['name'],lead=l,sx=0,sy=0)
                    for d in SH: im,x=shifted(e,k-l,s,np.array(d,float)); va.add(im,x,s,g+d,ep=e['name'],lead=l,sx=d[0],sy=d[1])
            for i,a in enumerate(q):
                b=next((x for x in q[i+1:] if x[2]=='grasp'),None)
                if a[2]=='grasp' or b is None or (i+1<len(q) and q[i+1][0]!=b[0]): continue
                m=px(s,e['S'][a[0]])
                for t in range(a[1],b[0],2): re_.add(e['img'](t),e['S'][t],s,px(s,e['S'][b[0]]),ep=e['name'],src='human',lead=b[0]-t,mx=m[0],my=m[1])
l=pd.read_csv(AUD/'labels.csv'); c=pd.read_csv(AUD/'closes_all.csv').merge(l[['run','staged','j6']],on='run'); c=c[c.j6].sort_values(['run','side','n']); g_=c.groupby(['run','side']); c['pl']=g_.label.shift(1); c['po']=g_.open.shift(1); c['pc']=g_.close.shift(1)
for r,g in c.groupby('run'):
    S=real_state(r); I=lambda t:cv2.cvtColor(real_img(r,t),cv2.COLOR_BGR2RGB)
    for a in g.itertuples():
        G=px(a.side,S[a.close])
        if a.n==1 or (a.pl in ('empty','none') and a.po>0):
            for u in (1,5,10):
                t=a.close-u
                if t<(0 if a.n==1 else a.po): continue
                im=I(t); o=opening(cv2.cvtColor(im,cv2.COLOR_RGB2BGR)); o=[np.nan]*4 if o is None else o; ro.add(im,S[t],a.side,G,ep=r,lead=u,kind='first' if a.n==1 else 'reopened',staged=a.staged,label=a.label,ox=o[0] if a.side=='L' else o[2],oy=o[1] if a.side=='L' else o[3])
        if a.n>1 and a.label=='grasp' and not a.staged and a.pl in ('empty','none') and a.po>0:
            m=px(a.side,S[int(a.pc)])
            for t in range(int(a.po),a.close,3): re_.add(I(t),S[t],a.side,G,ep=r,src='robot',lead=a.close-t,mx=m[0],my=m[1])
for z in (tr,va,re_,ro): z.done()
pr(f'samples train {len(tr.m)} unseen {len(va.m)} regrasp human {(re_.m.src=="human").sum()} robot {(re_.m.src=="robot").sum()} robot approach {len(ro.m)}')
mu,sd=tr.x[:,:14].mean(0),tr.x[:,:14].std(0)
class Head(nn.Module):
    def __init__(z,img,jt):
        super().__init__(); z.img=img;z.jt=jt; z.c=nn.Sequential(nn.Conv2d(512,32,1),nn.GELU(),nn.Flatten(),nn.Dropout(.3)); z.f=nn.Sequential(nn.Linear((2560 if img else 0)+(14 if jt else 0)+1,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,2))
    def forward(z,f,x): return z.f(torch.cat(([z.c(f)] if z.img else [])+([(x[:,:14]-mu)/sd] if z.jt else [])+[x[:,14:]],1))*10
def fit(img,jt,aug,seed):
    torch.manual_seed(seed); h=Head(img,jt).cuda(); i0=torch.tensor(np.flatnonzero(tr.m.sh.values<=aug)).cuda(); f=tr.fc if img=='crop' else tr.fw; o=torch.optim.AdamW(h.parameters(),1e-3,weight_decay=1e-2); n=3000
    sc=torch.optim.lr_scheduler.CosineAnnealingLR(o,n)
    for _ in range(n):
        b=i0[torch.randint(len(i0),(128,),device='cuda')]; q=(h(f[b].float(),tr.x[b])-tr.y[b]).abs().mean(); o.zero_grad(); q.backward(); o.step(); sc.step()
    h.eval(); return h
def pred(hs,z,img):
    f=z.fc if img=='crop' else z.fw
    with torch.inference_mode(): return np.mean([torch.cat([h(f[a:a+256].float(),z.x[a:a+256]) for a in range(0,len(f),256)]).cpu().numpy() for h in hs],0)
def rb(g,y,xs,n=1000):
    g=g[[y,*xs,'ep']].dropna(); f=lambda q:np.linalg.lstsq(np.c_[q[xs],np.ones(len(q))],q[y],rcond=None)[0][0]
    G=[x for _,x in g.groupby('ep')]; r=np.random.default_rng(0); v=[f(pd.concat([G[i] for i in r.integers(0,len(G),len(G))])) for _ in range(n)]; return '%.2f [%.2f,%.2f]'%(f(g),*np.percentile(v,[2.5,97.5]))
D0=pd.read_csv(AUD/'distance.csv'); ID={s:D0[(D0.label=='grasp')&~D0.staged&(D0.side==s)][['ox','oy']].median().values for s in 'LR'}; keep={}
fm=lambda t:'%+.1f [%+.1f,%+.1f]'%t
for name,img,jt,aug in (('joints',None,1,1),('crop',"crop",0,1),('crop+joints','crop',1,1),('crop, no shift aug','crop',0,0),('whole','whole',0,1),('whole+joints','whole',1,1),('whole, no shift aug','whole',0,0)):
    hs=[fit(img,jt,aug,k) for k in range(3)]; v=va.m.copy(); v[['ax','ay']]=pred(hs,va,img); v['e']=np.hypot(v.ax-v.tx,v.ay-v.ty); b=v[(v.sx==0)&(v.sy==0)]; pr(f'== {name}')
    pr('  unseen demos error px '+' '.join(f'l{l}: {g.e.median():.1f} (stay {np.hypot(g.tx,g.ty).median():.1f})' for l,g in b.groupby('lead')))
    m=v.merge(b[['ep','side','lead','ax','ay']],on=['ep','side','lead'],suffixes=('','0')); m['y_']=(m.ay-m.ay0)/m.sy.replace(0,np.nan); m['x_']=(m.ax-m.ax0)/m.sx.replace(0,np.nan)
    pr('  (1) slope on shifted demos '+' '.join(f'{s} l{l}: y {g.y_.median():.2f} x {g.x_.median():.2f};' for (s,l),g in m.groupby(['side','lead']) if l in (1,5,10,20)))
    pr(f'      leads <= 5: y {boot(m[m.lead<=5],"y_","ep")} x {boot(m[m.lead<=5],"x_","ep")}')
    w=ro.m.copy(); w[['ax','ay']]=pred(hs,ro,img); I=np.array([ID[s] for s in w.side]); w['mx']=w.ox+I[:,0]-w.hx; w['my']=w.oy+I[:,1]-w.hy; keep[name]=w
    for kd in ('first','reopened'):
        for s in 'LR':
            g=w[(w.kind==kd)&(w.side==s)&(w.lead<=5)]; pr(f'  (2) robot {kd} {s} lead <= 5, slope against the measured offset: y {rb(g,"ay",["my"])} x {rb(g,"ax",["mx"])} (n {len(g)}, runs {g.ep.nunique()}, sd offset y {g.my.std():.1f} x {g.mx.std():.1f}); staged y {rb(g[g.staged],"ay",["my"]) if g[g.staged].ep.nunique()>5 else "-"}')
    u=re_.m.copy(); u[['ax','ay']]=pred(hs,re_,img); u['e']=np.hypot(u.ax-u.tx,u.ay-u.ty); u['stay']=np.hypot(u.tx,u.ty); u['atmiss']=np.hypot(u.hx+u.tx-u.mx,u.hy+u.ty-u.my); u['cos']=(u.ax*u.tx+u.ay*u.ty)/(np.hypot(u.ax,u.ay)*u.stay+1e-9); keep['re_'+name]=u
    # correction relative to the missed place: predicted landing - missed place against true landing - missed place
    cx,cy=u.hx+u.ax-u.mx,u.hy+u.ay-u.my; tx,ty=u.hx+u.tx-u.mx,u.hy+u.ty-u.my; u['ccos']=(cx*tx+cy*ty)/(np.hypot(cx,cy)*np.hypot(tx,ty)+1e-9)
    j=keep['re_joints']; u['gs']=u.stay-u.e; u['gm']=u.atmiss-u.e; u['gj']=j.e-u.e; mean=np.mean
    for s in ('human','robot'):
        g=u[u.src==s]; k=g.groupby(['ep','side'])[['e','stay','atmiss','gs','gm','gj','ccos']].mean().reset_index(); pr(f'  (3) {s} regrasps ({len(k)} hands, {k.ep.nunique()} runs, {len(g)} frames): error {k.e.mean():.1f} px; staying {k.stay.mean():.1f}, missed place {k.atmiss.mean():.1f}; nearer than staying {fm(boot(k,"gs","ep",mean))}, than the missed place {fm(boot(k,"gm","ep",mean))}, than joints {fm(boot(k,"gj","ep",mean))}; cos of the correction from the missed place {fm(boot(k,"ccos","ep",mean)).replace("+0","+0")} ({k.ccos.mean():.2f})')
    torch.cuda.empty_cache()
pd.concat([w.assign(model=n) for n,w in keep.items() if not n.startswith('re_')]).to_csv(OUT/'probe_robot.csv',index=False,float_format='%.4g'); pd.concat([w.assign(model=n) for n,w in keep.items() if n.startswith('re_')]).to_csv(OUT/'probe_regrasp.csv',index=False,float_format='%.4g')
(OUT/'probe.txt').write_text('\n'.join(L))
