"""arm_touch_features/data.py と同じ入力 + 問い3の置き換え元 -> out/cache_*.npy, out/hold.npz"""
from pathlib import Path
WY=Path(__file__).resolve().parent
exec((WY.parent/'arm_touch_features/data.py').read_text().replace('Path(__file__).resolve().parent',f"Path('{WY}')",1))
gr=q[(q.label=='grasp')&(q.side=='R')]; em=q[(q.label=='empty')&(q.side=='R')&(q.held>=10)]; rg=np.random.default_rng(0); H={k:[] for k in ('S','I','C')}; mt=[]
row=lambda r,t:(np.asarray(st(r)[0][t],np.float32),np.asarray(im(r,t),np.uint8),con(r)[t].astype(np.float32))
for x in gr.itertuples():
    p=T.pos.get(x.run,getattr(x,'pos',np.nan)); e_=em[[T.pos.get(r,np.nan)==p for r in em.run]]; e_=e_ if len(e_) else em; d=e_.iloc[rg.integers(len(e_))]
    for l in (3,6,9):
        t=int(x.close)+l
        if t>=len(st(x.run)[0]) or x.close<20: continue
        z=[row(x.run,t),row(x.run,int(x.close)-20),row(d.run,int(d.close)+l)]
        for i,k in enumerate(('S','I','C')): H[k].append(np.stack([v[i] for v in z]))
        mt.append(x.run)
np.savez(WY/'out/hold.npz',**{k:np.stack(v) for k,v in H.items()},run=np.array(mt)); print('把持',len(mt),len(set(mt)))
