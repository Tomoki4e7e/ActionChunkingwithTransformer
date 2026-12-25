"""second check (added after run.py): all plan steps, and whether the read-out sees the synthetic shift"""
from run import *
f=pd.read_csv(ME/'score.csv'); f=f[f.xl.notna()]; S={r:next(real_episodes(str(ONLINE/f'eval_{r}'),1))['S'] for r in f.run.unique()}; R=[];A=[];FF=[]
E=[('o',0,0),('x',12,0),('x',-12,0),('y',0,10),('y',0,-10)]
G0=f[f.phase.isin(['G'])].copy(); G0['t']-=45; G0['phase']='G50'; G0['ph']='G50'; G0=G0[G0.t>=0]; f=pd.concat([f.assign(kind='real'),G0.assign(kind='real')])
for m in CK:
    p,n=pol(m); gr={}; n.backbones[0].register_forward_hook(lambda _,i,o:gr.__setitem__('F',o[0][0].detach()))
    def one(im,x,meta):
        V=[im if a=='o' else shift(im,dx,dy) for a,dx,dy in E]
        if any(v is None for v in V): return
        a=p([x]*5,[rgb(v) for v in V])[...,:18]; A.append(np.stack([np.stack([px(s,c) for c in a.reshape(-1,a.shape[-1])]).reshape(5,-1,2) for s in 'LR'])); FF.append(gr['F'].numpy().astype(np.float16)); R.append(dict(model=m,**meta))
    for r in f[f.model==m].itertuples():
        im=rd(r.run,int(r.t)); one(im,S[r.run][int(r.t)],dict(kind='real',run=r.run,t=r.t,side=r.side,ph=r.ph,phase=r.phase))
    for j,e in enumerate(demo_episodes(DATA,'test')):
        Q=e['S']
        for s,g in (('L',slice(7,9)),('R',slice(16,18))):
            w=Q[:,g].mean(1); mid=(w.max()+w.min())/2; op=np.argmax(w>mid); c=op+np.argmax(w[op:]<mid)
            if c<=op: continue
            for d in (50,20,5):
                t=int(c-d)
                if t<0: continue
                im=cv2.cvtColor(np.ascontiguousarray(e['img'](t)),cv2.COLOR_RGB2BGR)
                if opening(im) is not None: one(im,Q[t],dict(kind='demo',run=f'demo{j}',t=t,side=s,ph='demo',phase=f'demo{d}'))
    print(m,len(R),flush=True)
np.savez(ME/'run2.npz',A=np.array(A),F=np.array(FF)); pd.DataFrame(R).to_csv(ME/'run2.csv',index=False)
