"""Shared pieces of the v2 probe: feature sets of the frozen ④ backbone and the small head (as in ../probe.py)."""
import sys; from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
import torch,torch.nn as nn; torch.set_num_threads(4)
V2=Path(__file__).resolve().parent; OUT=V2/'out'
sys.path.insert(0,str(R/'analysis/regrasp_attention')); from opening import opening
from regrasp_reach_eval import Planner
from scene_shift import SceneShift,SceneShiftConfig
from diagnose import closes
SS=SceneShift(SceneShiftConfig(),DATA); AR=np.r_[0:7,9:16]; _P=[None]
def planner():
    if _P[0] is None: _P[0]=Planner(CK,'cuda')
    return _P[0]
def crop(im,s,x):
    h=px(s,x)+[18 if s=='L' else -18,-6]; M=np.float32([[320/112,0,160-h[0]*320/112],[0,240/84,120-h[1]*240/84]]); return cv2.warpAffine(im,M,(320,240),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def feats(I):
    P=planner(); N=P.model
    while not hasattr(N,'backbones'): N=N.model
    o=[]
    for a in range(0,len(I),64):
        with torch.inference_mode(): o.append(N.backbones[0](P.model.image_input(torch.from_numpy(np.stack(I[a:a+64])).permute(0,3,1,2).float().div(255).cuda()[:,None])[:,0])[0][0].half())
    return torch.cat(o)
def end_of(im_rgb,s):
    o=opening(cv2.cvtColor(np.ascontiguousarray(im_rgb),cv2.COLOR_RGB2BGR)); return np.full(2,np.nan) if o is None else np.array(o[:2] if s=='L' else o[2:],float)
class Set:
    """images -> crop (and optionally whole-image) features, targets (tx, ty) = remaining image move"""
    def __init__(z,whole=False): z.m=[];z.x=[];z.I=[];z.C=[];z.fw=[];z.fc=[];z.whole=whole
    def add(z,im,x,s,goal,**m):
        im=np.ascontiguousarray(im); z.I+=[im] if z.whole else []; z.C.append(crop(im,s,x)); z.x.append(np.r_[x[AR],s=='L']); h=px(s,x); z.m.append(dict(m,side=s,hx=h[0],hy=h[1],tx=goal[0]-h[0],ty=goal[1]-h[1]))
        if len(z.C)>=512: z.flush()
    def flush(z):
        if z.C: z.fc.append(feats(z.C)); z.C=[]
        if z.I: z.fw.append(feats(z.I)); z.I=[]
    def done(z): z.flush(); z.fc=torch.cat(z.fc); z.fw=torch.cat(z.fw) if z.fw else None; z.m=pd.DataFrame(z.m); z.x=torch.tensor(np.array(z.x),dtype=torch.float32).cuda(); z.y=torch.tensor(z.m[['tx','ty']].values,dtype=torch.float32).cuda(); return z
class Head(nn.Module):
    def __init__(z): super().__init__(); z.c=nn.Sequential(nn.Conv2d(512,32,1),nn.GELU(),nn.Flatten(),nn.Dropout(.3)); z.f=nn.Sequential(nn.Linear(2561,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,2))
    def forward(z,f,x): return z.f(torch.cat([z.c(f),x[:,14:]],1))*10
def fit(tr,seed,img='crop',idx=None,n=3000):
    torch.manual_seed(seed); h=Head().cuda(); i0=torch.tensor(np.arange(len(tr.m)) if idx is None else idx).cuda(); f=tr.fc if img=='crop' else tr.fw; o=torch.optim.AdamW(h.parameters(),1e-3,weight_decay=1e-2); sc=torch.optim.lr_scheduler.CosineAnnealingLR(o,n)
    for _ in range(n):
        b=i0[torch.randint(len(i0),(128,),device='cuda')]; q=(h(f[b].float(),tr.x[b])-tr.y[b]).abs().mean(); o.zero_grad(); q.backward(); o.step(); sc.step()
    h.eval(); return h
def pred(hs,z,img='crop'):
    f=z.fc if img=='crop' else z.fw
    with torch.inference_mode(): return np.mean([torch.cat([h(f[a:a+256].float(),z.x[a:a+256]) for a in range(0,len(f),256)]).cpu().numpy() for h in hs],0)
def hold(x,s): return [a for a,g in (('left',7),('right',16)) if x[g]<SS.threshold and a!=SD[s]]
def shifted(im,mk,x,s,d,edit=None):
    """v1 near-contact shift: the hand s stays, everything else moves by d"""
    h=hold(x,s); d=np.asarray(d,float); y,_=SS.relabel(x,np.zeros((1,216),np.float32),d,h,{}); i,m=(edit or SS.edit)(np.ascontiguousarray(im),mk,d,h); return i,y,m
def rob_slope(g,y,xs,grp='ep',n=1000,w=None):
    """OLS slope of y on xs[0] (others = covariates), 95 % interval by resampling runs"""
    g=g[[y,*xs,grp]].dropna(); f=lambda q:np.linalg.lstsq(np.c_[q[:,1:],np.ones(len(q))],q[:,0],rcond=None)[0][0]
    G=[x[[y,*xs]].to_numpy(float) for _,x in g.groupby(grp)]
    if len(G)<4: return (np.nan,)*3
    r=np.random.default_rng(0); v=[f(np.concatenate([G[i] for i in r.integers(0,len(G),len(G))])) for _ in range(n)]; return (f(np.concatenate(G)),*np.percentile(v,[2.5,97.5]))
S3=lambda t:'%.2f [%.2f,%.2f]'%tuple(t)
def runs():
    l=pd.read_csv(AUD/'labels.csv'); c=pd.read_csv(AUD/'closes_all.csv').merge(l[['run','staged','j6']],on='run'); c=c[c.j6].sort_values(['run','side','n']); g=c.groupby(['run','side']); c['pl']=g.label.shift(1); c['po']=g.open.shift(1); c['pc']=g.close.shift(1); c['pos']=c.run.str.extract(r'_([\d.]+)cm')[0].astype(float); return c
def rimg(r,t): return cv2.cvtColor(real_img(r,t),cv2.COLOR_BGR2RGB)
def masked_runs():
    """robot runs with SAM 2 masks: name -> masks(t)"""
    import csv; o={}
    for d in ('v4_rgb','v4_rgb_bin1215','v4_rgb_bin_k001_1215'):
        p=R/f'dataset/online_eval/{d}/online'; m={k:np.load(p/f'camera_right_{f}.packbits.npy',mmap_mode='r') for k,f in dict(garment='sock',body='foot',robot='robot',gripper='gripper').items()}
        for i,e in enumerate(csv.DictReader((p/'episodes.csv').open())): o.setdefault(e['episode'],(lambda t,i=i,m=m:{k:np.unpackbits(np.asarray(v[i,t]),axis=-1)[:,:320].astype(bool) for k,v in m.items()}))
    return o
