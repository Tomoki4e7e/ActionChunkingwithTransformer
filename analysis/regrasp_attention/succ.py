"""success cases: per-head attention, backbone, both passes of m13, occlusion maps. CPU. -> out/succ.npz, succ.csv"""
from run import *
import torch.nn.functional as TF
CK['guided']=sorted((ROOT/'log/sock_v4/off_nogeom').glob('*/policy_epoch_16000_seed_0.ckpt'))[-1]
TIP={'L':np.array([10,0]),'R':np.array([-8,0])}; tip=lambda s,q:px(s,q)+TIP[s]
def rows():
    c=pd.read_csv(REAL/'runs.csv'); c=c[(c.L1=='firm')&(c.R1=='firm')]; R=[]
    for r in c.itertuples():
        S=next(real_episodes(str(ONLINE/f'eval_{r.run}'),1))['S']; m=int(max(r.Lc,r.Rc))
        def add(s,t,ph,off): 
            if 0<=t<len(S): R.append(dict(kind='success',model=r.model,run=r.run,pos=r.pos,dressed=r.dressed,side=s,t=int(t),ph=ph,off=off))
        for s,k in (('L',r.Lc),('R',r.Rc)):
            for o in (60,40,20): add(s,k-o,'approach',-o)
            for o in (10,5,1): add(s,k-o,'last1s',-o)
            for o in (20,50,80): add(s,m+o,'hold',o)
            op=np.flatnonzero(S[m+30:,7 if s=='L' else 16]>.035)
            if len(op): add(s,m+30+op[0]+5,'release',0)
    ev=events(); ev=ev[ev['first']]
    for e in ev.itertuples():
        for o in (40,20): R.append(dict(kind='miss',model=e.model,run=e.run,pos=e.pos,side=e.side,t=int(e.close-o),ph='approach',off=-o))
        for o in (10,5,1): R.append(dict(kind='miss',model=e.model,run=e.run,pos=e.pos,side=e.side,t=int(e.close-o),ph='last1s',off=-o))
    g=pd.DataFrame([r for r in R if r['model']=='m4']).assign(model='guided'); D=[]
    for j,e in enumerate(demo_episodes(DATA,'test')):
        if j%2: continue
        S=e['S']
        for s,g_ in (('L',7),('R',16)):
            w=S[:,g_]; op=int(np.argmax(w>.035)); q=np.flatnonzero(w[op:]<.025)
            if not len(q): continue
            k=op+q[0]
            for m in ('m4','m13','guided'):
                for o,ph in ((40,'approach'),(20,'approach'),(5,'last1s')):
                    if k-o>=0: D.append(dict(kind='demo',model=m,run=f'demo{j}',pos=e['pos'],side=s,t=int(k-o),ph=ph,off=-o))
    return pd.concat([pd.DataFrame(R),g,pd.DataFrame(D)]).reset_index(drop=True)
if __name__=='__main__':
    f=rows(); print(f.groupby(['kind','model','ph']).size().unstack(),flush=True); dem={f'demo{j}':e for j,e in enumerate(demo_episodes(DATA,'test'))}
    S={r:next(real_episodes(str(ONLINE/f'eval_{r}'),1))['S'] for r in f.run.unique() if r[:4]!='demo'}; get=lambda r,t:(cv2.cvtColor(np.ascontiguousarray(dem[r]['img'](t)),cv2.COLOR_RGB2BGR),dem[r]['S'][t]) if r[:4]=='demo' else (rd(r,t),S[r][t])
    n0=len(f); Z={k:np.full((n0,)+s,np.nan,np.float32) for k,s in dict(feat=(8,10),arm=(8,8,10),grip=(8,8,10),occL=(8,10),occR=(8,10),occLg=(8,10),occRg=(8,10),img=(1,)).items()}; f[['xl','yl','xr','yr','lx','ly','rx','ry']]=np.nan; t0=time.time()
    for m in ('m4','m13','guided'):
        p,n=pol(m); g={}; n.backbones[0].register_forward_hook(lambda _,i,o:g.__setitem__('F',o[0][0].detach())); cap=[]; busy=[0]
        def hk(mod,a,k,o):
            if busy[0]: return
            busy[0]=1; k=dict(k); k['average_attn_weights']=False; k['need_weights']=True; cap.append(mod(*a,**k)[1].detach()); busy[0]=0
        n.transformer.decoder.layers[0].multihead_attn.register_forward_hook(hk,with_kwargs=True)
        cache={}
        for c,(i,r) in enumerate(f[f.model==m].iterrows()):
            im,x=get(r.run,int(r.t)); o=opening(im); f.loc[i,['lx','ly','rx','ry']]=np.r_[tip('L',x),tip('R',x)]
            if o is not None: f.loc[i,['xl','yl','xr','yr']]=np.array(o,float)
            key=(r.run,int(r.t)); need=r.off in (-20,-5)
            if key not in cache:
                cap.clear(); b=p([x],[rgb(im)])[0,:,:18]; A=[a[0,:,:20,-80:].mean(1).reshape(-1,8,10).numpy() for a in cap]; cache[key]=dict(feat=g['F'][0].abs().mean(0).numpy(),grip=A[0],arm=A[-1],np=len(A),base=b)
            q=cache[key]
            if need and 'occL' not in q:
                fill=cv2.GaussianBlur(im,(0,0),25); V=[]
                for a in range(8):
                    for c_ in range(10):
                        v=im.copy(); y,x0=a*30+15,c_*32+16; sl=(slice(max(0,y-20),y+20),slice(max(0,x0-20),x0+20)); v[sl]=fill[sl]; V.append(rgb(v))
                P=np.concatenate([p([x]*8,V[k:k+8])[...,:18] for k in range(0,80,8)])
                for s in 'LR':
                    q['occ'+s]=np.array([np.hypot(*(px(s,P[k,29])-px(s,q['base'][29]))) for k in range(80)]).reshape(8,10); gi=7 if s=='L' else 16; q['occ'+s+'g']=np.abs(P[:,:30,gi]-q['base'][:30,gi]).mean(1).reshape(8,10)*1000
            for k in Z:
                if k in q: Z[k][i]=q[k]
            if c%60==0: print(m,c,q['np'],A[0].shape if c==0 else '',round(time.time()-t0),flush=True)
        f.to_csv(ME/'succ.csv',index=False); np.savez(ME/'succ.npz',**Z)
    print('FINISHED')
