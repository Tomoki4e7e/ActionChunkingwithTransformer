"""Stage 1 (README): measurement, artefact, data or inability? -> out/stage1.txt, stage1_*.csv"""
from lib import *
L=[]
def pr(x): print(x,flush=True); L.append(str(x))
r0=np.random.default_rng(0); C=runs(); D=[]; tr=Set(); T2=Set(); T3=Set(); RO=Set()
def feather(im,mk,d,h):
    o,m=SS.edit(im,mk,d,h); a=np.any(o!=im,-1).astype(np.uint8); e=(cv2.dilate(a,np.ones((3,3)))-cv2.erode(a,np.ones((3,3))))>0; b=cv2.GaussianBlur(o,(5,5),1.2); f=SS_free(mk,h); q=o.copy(); q[e&~f]=b[e&~f]; return q,m
def SS_free(mk,h):
    from scene_shift import split_arms
    a=split_arms(mk['robot']&~SS.static,mk['gripper']); c=np.zeros_like(mk['robot'])
    for x in ('left','right'): c|=a[x] if x not in h else False
    return c
for sp in ('train','test','eval'):
    for e in episodes(sp):
        S=e['S']; pos=float(e['name'].split('_sock_')[1].split('cm')[0])
        for s in 'LR':
            q=closes(S.astype(float),s)
            if not q: continue
            if q[0][2]=='grasp':
                k=q[0][0]; g=px(s,S[k])
                for l in (1,3,5,10,20,30):
                    if k-l>=0: o=end_of(e['img'](k-l),s); h=px(s,S[k-l]); gm=e['masks'](k-l)['gripper']; D.append(dict(src='demo',split=sp,ep=e['name'],pos=pos,side=s,lead=l,ox=o[0],oy=o[1],hx=h[0],hy=h[1],gx=g[0],gy=g[1]))
            if sp=='train':
                a=next((a for a in q if a[2]=='grasp'),None)
                if a is None: continue
                g=px(s,S[a[0]])
                for l in (0,1,2,3,5,7,10,14,20,30):
                    if a[0]-l<0: continue
                    t=a[0]-l; tr.add(e['img'](t),S[t],s,g,ep=e['name'],sh=0)
                    for _ in range(2): d=np.array([r0.uniform(-12,12),r0.uniform(-23,23)]); im,x,_m=shifted(e['img'](t),e['masks'](t),S[t],s,d); tr.add(im,x,s,g+d,ep=e['name'],sh=1)
            elif q[0][2]=='grasp':
                for l in (1,5):
                    t=k-l
                    if t<0: continue
                    im0,mk,x0=e['img'](t),e['masks'](t),S[t]; T2.add(im0,x0,s,g,ep=e['name'],lead=l,kind='base',ax=0,ay=0,nx=0,ny=0)
                    for a in ((8,0),(-8,0),(0,12),(0,-12)):
                        for kind,ed in (('single',None),('feather',feather)): im,x,m=shifted(im0,mk,x0,s,a,ed); T2.add(im,x,s,g+a,ep=e['name'],lead=l,kind=kind,ax=a[0],ay=a[1],nx=a[0],ny=a[1])
                        im,x,m=shifted(im0,mk,x0,s,a); i2,x2,_m=shifted(im,m,x,s,(-a[0],-a[1])); T2.add(i2,x2,s,g,ep=e['name'],lead=l,kind='net0',ax=a[0],ay=a[1],nx=0,ny=0)
                    for _ in range(4): a=np.array([r0.uniform(-10,10),r0.uniform(-16,16)]); n=np.array([r0.uniform(-10,10),r0.uniform(-16,16)]); im,x,m=shifted(im0,mk,x0,s,a); i2,x2,_m=shifted(im,m,x,s,n-a); T2.add(i2,x2,s,g+n,ep=e['name'],lead=l,kind='double',ax=a[0],ay=a[1],nx=n[0],ny=n[1])
MR=masked_runs(); pr(f'robot runs after the joint_6 fix {C.run.nunique()}, with masks {len(set(C.run)&set(MR))}')
for r,g in C.groupby('run'):
    S=real_state(r)
    for a in g[g.n==1].itertuples():
        G=px(a.side,S[a.close])
        for u in (1,3,5,10,20,30):
            t=a.close-u
            if t<0: continue
            im=rimg(r,t); o=end_of(im,a.side); h=px(a.side,S[t]); D.append(dict(src='robot',split='staged' if a.staged else 'natural',ep=r,pos=a.pos,side=a.side,lead=u,label=a.label,ox=o[0],oy=o[1],hx=h[0],hy=h[1],gx=G[0],gy=G[1]))
            RO.add(im,S[t],a.side,G,ep=r,lead=u,ox=o[0],oy=o[1],pos=a.pos,staged=a.staged,label=a.label)
            if r in MR and u in (1,5,10):
                mk=MR[r](t); T3.add(im,S[t],a.side,G,ep=r,lead=u,dx=0,dy=0,area=int(mk['garment'].sum()))
                for d in ((8,0),(-8,0),(0,12),(0,-12)): i2,x2,_m=shifted(im,mk,S[t],a.side,d); T3.add(i2,x2,a.side,G+d,ep=r,lead=u,dx=d[0],dy=d[1],area=int(mk['garment'].sum()))
D=pd.DataFrame(D); D.to_csv(OUT/'stage1_ruler.csv',index=False,float_format='%.5g')
for z in (tr,T2,T3,RO): z.done()
hs=[fit(tr,k) for k in range(3)]
pr('== T1 ruler: hand at the firm close = a * opening + c'); FIT={}
for s in 'LR':
    for ax in 'xy':
        for nm,q in (('demo train',D[(D.src=='demo')&(D.split=='train')&(D.lead==5)&(D.side==s)]),('robot firm',D[(D.src=='robot')&(D.split=='natural')&(D.label=='grasp')&(D.lead==5)&(D.side==s)])):
            q=q.dropna(subset=['oy']); X=np.c_[q.ox,q.oy,np.ones(len(q))]; w=np.linalg.lstsq(X,q['g'+ax],rcond=None)[0]; old=(q['g'+ax]-q['o'+ax]); res=q['g'+ax]-X@w; FIT[(nm,s,ax)]=w
            pr(f'{s} {ax} {nm}: a {S3(rob_slope(q,"g"+ax,["o"+ax]))}; sd of the grasp offset, old ruler {old.std():.1f} px, within a sock position {old.groupby(q.pos).std().mean():.1f}, after the fit {res.std():.1f} (n {len(q)}); offset by position '+' '.join(f'{p:g}:{v:+.1f}' for p,v in old.groupby(q.pos).mean().items()))
for s in 'LR':
    for src in ('demo','robot'):
        q=D[(D.src==src)&(D.side==s)&D.lead.isin([5,10])].pivot_table(index='ep',columns='lead',values=['ox','oy']); pr(f'{s} {src} opening jitter between leads 5 and 10 (sd of difference / sqrt2): x {(q["ox"][5]-q["ox"][10]).std()/2**.5:.1f} y {(q["oy"][5]-q["oy"][10]).std()/2**.5:.1f}; robust (MAD) x {1.48*(q["ox"][5]-q["ox"][10]).abs().median()/2**.5:.1f} y {1.48*(q["oy"][5]-q["oy"][10]).abs().median()/2**.5:.1f}')
off0={s:(D[(D.src=='robot')&(D.split=='natural')&(D.label=='grasp')&(D.lead==5)&(D.side==s)][['gx','gy']].values-D[(D.src=='robot')&(D.split=='natural')&(D.label=='grasp')&(D.lead==5)&(D.side==s)][['ox','oy']].values) for s in 'LR'}; off0={s:np.nanmedian(v,0) for s,v in off0.items()}
def ruler(d):
    d=d.copy()
    for s in 'LR':
        i=d.side==s
        for j,ax in enumerate('xy'):
            w=FIT[('demo train',s,ax)]; d.loc[i,'old'+ax]=d.loc[i,'o'+ax]+off0[s][j]-d.loc[i,'h'+ax]; d.loc[i,'new'+ax]=d.loc[i,'ox']*w[0]+d.loc[i,'oy']*w[1]+w[2]-d.loc[i,'h'+ax]
    return d
pr('== ceiling: true remaining move of the demonstrators against the measured offset'); D=ruler(D); D['tx'],D['ty']=D.gx-D.hx,D.gy-D.hy
for s in 'LR':
    for ax in 'yx':
        for ld in ((1,3,5),(10,),(20,30)):
            o=[]
            for nm in ('old','new'): q=D[(D.src=='demo')&(D.side==s)&D.lead.isin(ld)]; o.append(f'{nm} {S3(rob_slope(q,"t"+ax,[nm+ax]))} sd {q[nm+ax].std():.1f}')
            pr(f'{s} {ax} lead {ld}: '+' | '.join(o))
pr('== v1 crop head on robot first approaches with both rulers'); m=ruler(RO.m); m[['px','py']]=pred(hs,RO); m.to_csv(OUT/'stage1_robot.csv',index=False,float_format='%.5g')
for s in 'LR':
    for ax in 'yx':
        for nm,q in (('natural',m[~m.staged]),('staged',m[m.staged])):
            for ld in ((1,3,5),(20,30)): q2=q[(q.side==s)&q.lead.isin(ld)]; pr(f'{s} {ax} {nm} lead {ld}: old {S3(rob_slope(q2,"p"+ax,["old"+ax]))} sd {q2["old"+ax].std():.1f} | position-aware {S3(rob_slope(q2,"p"+ax,["new"+ax]))} sd {q2["new"+ax].std():.1f} (runs {q2.ep.nunique()})')
pr('== T2 edits on unseen demos, leads 1 and 5'); m=T2.m.copy(); m[['px','py']]=pred(hs,T2); b=m[m.kind=='base'].set_index(['ep','side','lead'])[['px','py']]; k=m.set_index(['ep','side','lead']).index; m['ex']=m.px.values-b.loc[k].px.values; m['ey']=m.py.values-b.loc[k].py.values; m.to_csv(OUT/'stage1_edits.csv',index=False,float_format='%.5g')
for s in 'LR':
    q=m[m.side==s]
    for ax in 'yx':
        o=[]
        for kd in ('single','feather'): o.append(f'{kd} slope {S3(rob_slope(q[(q.kind==kd)&(q["n"+ax]!=0)],"e"+ax,["n"+ax]))}')
        z=q[(q.kind=='net0')&(q['a'+ax]!=0)]; o.append(f'net-0 move per px of the hidden edit {S3(rob_slope(z,"e"+ax,["a"+ax]))}'); z=q[q.kind=='double']; o.append(f'double: alpha {S3(rob_slope(z,"e"+ax,["n"+ax,"a"+ax]))} beta {S3(rob_slope(z,"e"+ax,["a"+ax,"n"+ax]))}'); pr(f'{s} {ax}: '+'; '.join(o))
pr('== T3 edited robot frames'); m=T3.m.copy(); m[['px','py']]=pred(hs,T3); b=m[(m.dx==0)&(m.dy==0)].set_index(['ep','side','lead'])[['px','py']]; k=m.set_index(['ep','side','lead']).index; m['ex']=m.px.values-b.loc[k].px.values; m['ey']=m.py.values-b.loc[k].py.values; m.to_csv(OUT/'stage1_robotedit.csv',index=False,float_format='%.5g')
for s in 'LR':
    for ax in 'yx': pr(f'{s} {ax}: '+' '.join(f'lead {u}: {S3(rob_slope(m[(m.side==s)&(m.lead==u)&(m["d"+ax]!=0)],"e"+ax,["d"+ax]))}' for u in (1,5,10))+f' (runs {m[m.side==s].ep.nunique()})')
(OUT/'stage1.txt').write_text('\n'.join(L)); torch.save([h.state_dict() for h in hs],OUT/'head_v1.pt')
