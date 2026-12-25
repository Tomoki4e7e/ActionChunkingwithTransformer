"""CPU. attention, backbone read-out, plan tests -> out/maps.npz, out/plan.csv, out/probe_*.npz"""
from edit import *; import time, torch; torch.set_num_threads(4)
from regrasp_reach_eval import Planner, real_episodes, demo_episodes; import modality_split_act as MS; from attention_eval import AttentionTap
CK={'m4':ROOT/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt','m13':ROOT/'log/sock_v4/off_nogeom_noattn_handsplit/20261223_0721_38/policy_epoch_16000_seed_0.ckpt'}
FIT=dict(np.load(DATA/'scene_shift_fit.npz')); SD={'L':'left','R':'right'}; px=lambda s,q:FIT[f'J_{SD[s]}']@q[ARM[s]]+FIT[f'b_{SD[s]}']
MAN={('m4bin_normal_5cm_02',t):np.array([122,85,155,87.]) for t in range(400,540)}
def fr():
    f=frames(events()); x=f[f.phase.isin(['A','D','G'])].copy(); x['t']-=15; x['phase']+='20'; f=pd.concat([f,x]); return f[f.t>=0].reset_index(drop=True)
def pol(m):
    p=Planner(CK[m],'cpu'); n=p.model
    while not hasattr(n,'transformer'): n=n.model
    if m=='m13' and not hasattr(n,'_modality_split'): MS.install(n)
    return p,n
def box(im,c,w=64,h=28):
    v=im.copy(); x0,y0=int(np.clip(c[0]-w//2,0,320-w)),int(np.clip(c[1]-h//2,0,240-h)); v[y0:y0+h,x0:x0+w]=cv2.GaussianBlur(im,(0,0),25)[y0:y0+h,x0:x0+w]; return v
rgb=lambda v:cv2.cvtColor(v,cv2.COLOR_BGR2RGB)
if __name__=='__main__':
    f=fr(); S={r:next(real_episodes(str(ONLINE/f'eval_{r}'),1))['S'] for r in f.run.unique()}; print(len(f),flush=True); O=[];M={k:[] for k in ('dec','roll','feat','F')};rows=[]; t0=time.time()
    pol_={m:pol(m) for m in CK}
    for m,(p,n) in pol_.items(): n.grab={}; n.backbones[0].register_forward_hook(lambda _,i,o,n=n:n.grab.__setitem__('F',o[0][0].detach()))
    taps={m:AttentionTap(type('X',(),{'model':n})()) for m,(p,n) in pol_.items()}
    for i,r in f.iterrows():
        im=rd(r.run,int(r.t)); o=MAN.get((r.run,int(r.t))); o=opening(im) if o is None else o; O.append(o if o is not None else [np.nan]*4); x=S[r.run][int(r.t)]; p,n=pol_[r.model]; V=[('orig',im)]
        if o is not None:
            c=np.array([(o[0]+o[2])/2,(o[1]+o[3])/2]); e=np.array(o[:2] if r.side=='L' else o[2:])
            V+=[(f'{a}{d:+d}',shift(im,*((d,0) if a=='x' else (0,d)))) for a,d in (('x',12),('x',-12),('y',10),('y',-10))]+[('cover_open',box(im,c)),('cover_toe',box(im,c+[0,75])),('cover_floor',box(im,[c[0]+100,185])),('cover_chair',box(im,[c[0]-10,200])),('cover_hand',box(im,px(r.side,x)))]
        V=[v for v in V if v[1] is not None]; full=[];
        for a in range(0,len(V),8):
            full.append(p([x]*len(V[a:a+8]),[rgb(v) for _,v in V[a:a+8]])[...,:18])
            if a==0:
                d,ro=taps[r.model].rollout(20); M['dec'].append(d[0,-80:].numpy().reshape(8,10)); M['roll'].append(ro[0,-80:].numpy().reshape(8,10)); F=n.grab['F'][0]; M['feat'].append(F.abs().mean(0).numpy()); M['F'].append(F.numpy().astype(np.float16))
        full=np.concatenate(full); now=px(r.side,x)
        for (k,_),c_ in zip(V,full):
            q=px(r.side,c_[29]); q2=px(r.side,c_[49]); rows.append(dict(i=i,edit=k,px=q[0],py=q[1],px50=q2[0],py50=q2[1],nx=now[0],ny=now[1]))
        if i%50==0: print(i,round(time.time()-t0),flush=True)
    f[['xl','yl','xr','yr']]=np.array(O); f.to_csv(ME/'frames.csv',index=False); np.savez(ME/'maps.npz',**{k:np.array(v) for k,v in M.items()}); pd.DataFrame(rows).to_csv(ME/'plan.csv',index=False,float_format='%.4g'); print('plan done',flush=True)
    for m,(p,n) in pol_.items():
        X=[];Y=[];Q=[];G=[]
        for sp,k in (('train',10),('test',10),('eval',10)):
            for j,e in enumerate(demo_episodes(DATA,sp)):
                for t in np.linspace(0,len(e['S'])*.8,k).astype(int):
                    im=e['img'](int(t)); o=opening(cv2.cvtColor(np.ascontiguousarray(im),cv2.COLOR_RGB2BGR))
                    if o is None: continue
                    with torch.inference_mode(): n.backbones[0](p.model.image_input(torch.from_numpy(np.ascontiguousarray(im)).permute(2,0,1).float().div(255)[None,None])[:,0])
                    X.append(n.grab['F'][0].numpy().astype(np.float16)); Y.append([(o[0]+o[2])/2,(o[1]+o[3])/2]); Q.append(e['S'][t,:18]); G.append((sp,j))
        np.savez(ME/f'probe_{m}.npz',X=np.array(X),Y=np.array(Y),Q=np.array(Q),sp=np.array([g[0] for g in G]),ep=np.array([g[1] for g in G])); print(m,len(X),round(time.time()-t0),flush=True)
    print('FINISHED')
