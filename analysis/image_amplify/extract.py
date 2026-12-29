"""frozen feature maps (position kept) and half-size images around closes -> $OUT/<part>.npz ; part = demo | real"""
from common import *; import time
sys.path[:0]=[str(A/'slip_diagnosis')]
from regrasp_reach_eval import Planner,demo_episodes; from PIL import Image
OUT=Path(sys.argv[2]); m=Planner(CK/'policy_epoch_16000_seed_0.ckpt','cuda').model; F,I,K,Q=[],[],[],[]; t0=time.time()
@torch.inference_mode()
def fmap(fr): x=torch.from_numpy(np.stack(fr)).permute(0,3,1,2).float().div(255).cuda()[:,None]; return m.model.input_proj(m.model.backbones[0](m.image_input(x)[:,0])[0][0]).half().cpu().numpy()
def add(name,src,S,img,h,c,s,ts,kind):
    ts=[int(t) for t in ts if 0<=t<len(S)]
    if not ts: return
    fr=[np.array(img(t)) for t in ts]; F.append(fmap(fr)); I.append(np.stack([np.asarray(Image.fromarray(f).resize((f.shape[1]//4,f.shape[0]//4),Image.BOX)) for f in fr])); x=prep(S); p=pos(S[:,ARM[h]],h)
    for t in ts: K.append((name,src,h,c,s,t,kind)); Q.append(np.r_[x[t],p[s]-p[t]])
if sys.argv[1]=='demo':
    for sp in ('train','eval','test'):
        for e in demo_episodes(R/DS,sp):
            S=np.asarray(e['S']); ok,q=clean(S)
            for h in 'RL':
                if ok: c=q[h][0][0]; add(e['name'],sp,S,e['img'],h,c,c,[*range(c-15,c-1,2),c+5,c+10],'clean')
                else:
                    g=q[h]
                    for u,v in zip(g[:-1],g[1:]):
                        if u[2]=='empty' and v[2]=='grasp': add(e['name'],sp,S,e['img'],h,u[0],v[0],[u[0]-3,u[0]+5],'human_regrasp')
else:
    cols=[f'observed_{i}' for i in range(216)]; O=R/'output/online'; cl=pd.read_csv(A/'plan_touch_gap/out/closes.csv'); cl=cl[(cl.n==1)&cl.miss.notna()&cl.grp.isin(['trial','other'])&(cl.h=='R')]
    seg=pd.read_csv(A/'regrasp_from_logs/out/segments.csv'); at=pd.read_csv(A/'real_1224/regrasp/attempts.csv'); at=at[at.side=='R']
    for r in cl.itertuples():
        run_=r.tag.split('__')[1]; S=pd.read_csv(O/run_/'inference.csv',usecols=cols)[cols].to_numpy(); add(run_,r.grp,S,lambda t:Image.open(O/run_/f'inputs/{t:06d}.png').convert('RGB'),'R',r.close,r.close,[r.close-10,r.close-3,r.close+5,r.close+10],'miss' if r.miss==1 else 'firm')
    for r in seg.itertuples():
        g=at[(at.run==r.run)&(at.close<r.close)&(at.label=='empty')].sort_values('close')
        if len(g): c=int(g.close.iloc[-1]); S=pd.read_csv(O/r.run/'inference.csv',usecols=cols)[cols].to_numpy(); add(r.run,'regrasp',S,lambda t:Image.open(O/r.run/f'inputs/{t:06d}.png').convert('RGB'),'R',c,int(r.close),[c-3,c+5],'regrasp')
np.savez(OUT/f'{sys.argv[1]}.npz',F=np.concatenate(F),I=np.concatenate(I),Q=np.array(Q,np.float32),K=np.array(K,dtype=str)); print(sys.argv[1],np.concatenate(F).shape,np.concatenate(I).shape,round(time.time()-t0),'s')
