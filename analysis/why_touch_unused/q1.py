"""問い1,2 -> out/q1.txt"""
from base import *; from residual_tactile import load_demos; import torch.nn as nn, torch.nn.functional as FF; from sklearn.decomposition import PCA
DS=R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'; FT=AF.ArmTouchFeatures(R/'log/arm_touch_features/s1'); out=[]; say=lambda s:(print(s,flush=True),out.append(s))
def demos(sp):
    X,Y,g,IM=[],[],[],[]; im_=np.load(DS/sp/'camera_right.npy',mmap_mode='r')
    for i,(n,s) in enumerate(load_demos(DS,sp)): t=np.arange(0,len(s),5); X.append(s[t,:36]); Y.append(np.linalg.norm(FT.contact(s)[t],axis=2)); g+=[f'{sp}{i}']*len(t); IM.append(np.asarray(im_[i,:len(s)][t]))
    return np.concatenate(X),np.concatenate(Y),np.array(g),np.concatenate(IM)
Dt=demos('train'); a,b=demos('test'),demos('eval'); Du=tuple(np.concatenate([x,y]) for x,y in zip(a,b)); M=pd.read_csv(WY/'out/meta.csv',keep_default_na=False); r=M.index[M.k=='c'].to_numpy(); G=M.loc[r]; Sr=np.load(WY/'out/cache_S.npy')[r][:,:36]; Yr=np.linalg.norm(np.load(WY/'out/cache_C.npy')[r],axis=2); Ir=np.load(WY/'out/cache_I.npy',mmap_mode='r'); ixr=G.i.to_numpy()
W={0:7,1:16}; TH={h:.5*np.median(Dt[1][Dt[0][:,W[h]]<.025,h]) for h in W}; say(f'学習用 {len(Dt[2])}フレーム、未使用 {len(Du[2])}（{len(set(Du[2]))}試行）。接触ありの境目 左 {TH[0]:.0f} 右 {TH[1]:.0f}')
def imf(n):
    m=Mod(n); bb=m.m.model.backbones[0]; f=lambda I,ix: np.concatenate([FF.adaptive_avg_pool2d(bb(m.m.image_input(torch.from_numpy(np.asarray(I[ix[k:k+128]])).permute(0,3,1,2).float().div(255).cuda()[:,None])[:,0])[0][0],2).flatten(1).cpu().numpy() for k in range(0,len(ix),128)])
    with torch.inference_mode(): v=[f(Dt[3],np.arange(len(Dt[2]))),f(Du[3],np.arange(len(Du[2]))),f(Ir,ixr)]
    del m; torch.cuda.empty_cache(); p=PCA(64,random_state=0).fit(v[0]); return [p.transform(x) for x in v]
Q={n:imf(n) for n in ('④','①pc4','②s1')}
low={'幅':[7,16],'トルク':list(range(18,36)),'関節':[*range(7),*range(9,16)]}
def feats(keys,img): return [np.concatenate([Q[img][i] if k=='画像' else X[:,low[k]] for k in keys],1) for i,X in enumerate((Dt[0],Du[0],Sr))]
def fit(F_,y):
    mu,sd=F_[0].mean(0),F_[0].std(0)+1e-6; T_=[torch.tensor((f-mu)/sd,dtype=torch.float32,device='cuda').clamp(-6,6) for f in F_]; s=y.mean(0),y.std(0); yt=torch.tensor((y-s[0])/s[1],dtype=torch.float32,device='cuda'); P=[0,0,0]
    for k in range(3):
        torch.manual_seed(k); N=nn.Sequential(nn.Linear(T_[0].shape[1],128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,2)).cuda(); o=torch.optim.AdamW(N.parameters(),1e-3,weight_decay=1e-2)
        for _ in range(1500): i=torch.randint(len(yt),(512,),device='cuda'); l=((N(T_[0][i])-yt[i])**2).mean(); o.zero_grad(); l.backward(); o.step()
        N.eval()
        with torch.no_grad(): P=[p+N(t).cpu().numpy()/3 for p,t in zip(P,T_)]
    return [p*s[1]+s[0] for p in P]
def r2(y,p,g):
    d=pd.DataFrame({'g':g,'a':(y-p)**2,'b':(y-y.mean())**2}).groupby('g').sum().to_numpy(); i=np.random.default_rng(0).integers(0,len(d),(1000,len(d))); v=1-d[i,0].sum(1)/d[i,1].sum(1); return f'{1-d[:,0].sum()/d[:,1].sum():.2f} [{np.percentile(v,2.5):.2f},{np.percentile(v,97.5):.2f}]'
AL=['画像','幅','トルク','関節']; J=[(['画像'],'④'),(['画像'],'①pc4'),(['画像'],'②s1'),(['幅'],'④'),(['トルク'],'④'),(['関節'],'④'),(AL,'④'),(AL,'①pc4'),(AL,'②s1')]+[([k for k in AL if k!=d],'④') for d in AL]
for ks,n in J:
    P=fit(feats(ks,n),Dt[1]); o=[]
    for h,l in ((0,'左'),(1,'右')):
        c=Du[0][:,W[h]]<.025; side=(G.dom==('L','R')[h]).to_numpy(); e,g=side&(G.d=='empty').to_numpy(),side&(G.d=='grasp').to_numpy(); q=P[2][:,h]>TH[h]; o.append(f"{l} 未使用教示の説明率 {r2(Du[1][:,h],P[1][:,h],Du[2])}（閉じている間だけ {r2(Du[1][c,h],P[1][c,h],Du[2][c])}） 実機で接触ありと予測: 空振り {ci(q[e]*100.,G.run[e].to_numpy(),0)}% 把持 {ci(q[g]*100.,G.run[g].to_numpy(),0)}%")
    say(('+'.join(ks) if len(ks)<4 else '全部')+(f'（画像={n}）' if '画像' in ks else '')+': '+' ‖ '.join(o))
for h,l in ((0,'左'),(1,'右')):
    side=(G.dom==('L','R')[h]).to_numpy(); say(f"実際の強さで接触あり {l}: "+' '.join(f"{a} {ci((Yr[side&(G.d==d).to_numpy(),h]>TH[h])*100.,G.run[side&(G.d==d).to_numpy()].to_numpy(),0)}%" for a,d in (('空振り','empty'),('把持','grasp'))))
(WY/'out/q1.txt').write_text('\n'.join(out)+'\n')
