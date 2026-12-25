"""Stage 3 gate (README) -> out/gate.txt, gate_*.csv"""
from lib import *
from scene_shift_near import NearSceneShift,NearShiftConfig
N=NearSceneShift(NearShiftConfig(p=1.),DATA); L=[]; r=np.random.default_rng(0)
def pr(x): print(x,flush=True); L.append(str(x))
def ed(sw):
    def f(im,mk,d,h): N.swing=sw; return N.edit(im,mk,d,h)
    return f
tr=Set(); va=Set(); ro=Set(); RE=Set(); FA=[]; C=runs(); MR=masked_runs()
SH=[('rigid',(v,0)) for v in (-20,-12,-6,6,12,20)]+[('swing',(v,0)) for v in (-20,-12,-6,6,12,20)]+[('rigid',(0,v)) for v in (-23,-12,12,23)]
def edits(z,im,mk,x,s,g,**m):
    z.add(im,x,s,g,kind='base',dx=0,dy=0,**m)
    for kd,d in SH: i,y,_=shifted(im,mk,x,s,d,ed(kd=='swing')); z.add(i,y,s,g+d,kind=kd,dx=d[0],dy=d[1],**m)
for sp in ('train','test','eval'):
    for e in episodes(sp):
        S=e['S']; pos=float(e['name'].split('_sock_')[1].split('cm')[0])
        for s in 'LR':
            q=closes(S.astype(float),s)
            if sp=='train':
                a=next((a for a in q if a[2]=='grasp'),None)
                if a is None: continue
                g=px(s,S[a[0]]); o=end_of(e['img'](max(a[0]-5,0)),s); FA.append((s,o[0],o[1],g[0],g[1]))
                for l in (0,1,2,3,5,7,10,14,20,30):
                    t=a[0]-l
                    if t<0: continue
                    tr.add(e['img'](t),S[t],s,g,ep=e['name'],sh=0)
                    for _ in range(3): an,ra=r.uniform(0,2*np.pi),r.uniform()**.5; d=np.array([20*ra*np.cos(an),N.range[1]*ra*np.sin(an)]); im,x,_m=shifted(e['img'](t),e['masks'](t),S[t],s,d,ed(r.random()<.5)); tr.add(im,x,s,g+d,ep=e['name'],sh=1)
            elif q and q[0][2]=='grasp':
                for l in (1,3,5,10):
                    if q[0][0]-l>=0: t=q[0][0]-l; edits(va,e['img'](t),e['masks'](t),S[t],s,px(s,S[q[0][0]]),ep=e['name'],lead=l)
for a in C[C.n==1].itertuples():
    S=real_state(a.run); G=px(a.side,S[a.close]); mv=a.staged and a.side==('L' if 'missL' in a.run else 'R')
    for u in sorted({1,3,5,10,20,30}|(set(range(2,62,2)) if mv else set())):
        t=a.close-u
        if t<0: continue
        im=rimg(a.run,t); o=end_of(im,a.side); ro.add(im,S[t],a.side,G,ep=a.run,lead=u,ox=o[0],oy=o[1],staged=a.staged,moved=mv)
        if a.run in MR and u in (1,5): edits(RE,im,MR[a.run](t),S[t],a.side,G,ep=a.run,lead=u)
for z in (tr,va,ro,RE): z.done()
h1=[]
for w in torch.load(OUT/'head_v1.pt'): h=Head().cuda(); h.load_state_dict(w); h1.append(h.eval())
i0=np.flatnonzero(tr.m.sh.values==0); H={'no shift':[fit(tr,k,idx=i0) for k in range(3)],'v1':h1,'v2':[fit(tr,k) for k in range(3)]}; torch.save([h.state_dict() for h in H['v2']],OUT/'head_v2.pt')
FA=pd.DataFrame(FA,columns=['s','ox','oy','gx','gy']).dropna(); FT={(s,ax):np.linalg.lstsq(np.c_[q.ox,q.oy,np.ones(len(q))],q['g'+ax],rcond=None)[0] for s,q in FA.groupby('s') for ax in 'xy'}
def resp(z,hs):
    m=z.m.copy(); m[['px','py']]=pred(hs,z); b=m[m.kind=='base'].set_index(['ep','side','lead'])[['px','py']]; k=m.set_index(['ep','side','lead']).index; m['rx']=(m.px.values-b.loc[k].px.values)/m.dx.replace(0,np.nan); m['ry']=(m.py.values-b.loc[k].py.values)/m.dy.replace(0,np.nan); return m
ER={}
for n,hs in H.items():
    pr(f'==== {n}')
    for nm,z in (('G1 unseen demos',va),('G2a robot frames edited',RE)):
        m=resp(z,hs); m.to_csv(OUT/f'gate_{nm[:3].strip()}_{n.replace(" ","")}.csv',index=False,float_format='%.4g')
        for s in 'LR':
            q=m[(m.side==s)&(m.lead<=5)]; o=[]
            for kd in ('rigid','swing'): o.append(f'x {kd} <=12: '+S3(boot(q[(q.kind==kd)&q.dx.abs().between(1,12)],'rx','ep'))+f' (20: {q[(q.kind==kd)&(q.dx.abs()==20)].rx.median():.2f})')
            o.append('y <=12: '+S3(boot(q[q.dy.abs()==12],'ry','ep'))+f' (23: {q[q.dy.abs()==23].ry.median():.2f})'); pr(f'{nm} {s}: '+'; '.join(o))
    m=ro.m.copy(); m[['px','py']]=pred(hs,ro); m['gx']=m.hx+m.px; m['gy']=m.hy+m.py
    for s in 'LR':
        for ax in 'xy': w=FT[s,ax]; i=m.side==s; m.loc[i,'new'+ax]=m.ox[i]*w[0]+m.oy[i]*w[1]+w[2]-m.loc[i,'h'+ax]
    m.to_csv(OUT/f'gate_robot_{n.replace(" ","")}.csv',index=False,float_format='%.5g')
    d=pd.DataFrame([dict(run=k,side=g.side.iloc[0],**{f'd_{c}':g[g.lead<=8][c].median()-g[g.lead.between(40,60)][c].median() for c in ('ox','oy','gx','gy')}) for k,g in m[m.moved].groupby('ep')])
    pr(f'G2b moved socks, within run: L x {S3(rob_slope(d[d.side=="L"],"d_gx",["d_ox"],"run"))} (n {(d.side=="L").sum()}), R y {S3(rob_slope(d[d.side=="R"],"d_gy",["d_oy"],"run"))} (n {(d.side=="R").sum()})')
    for s in 'LR':
        q=m[(m.side==s)&m.lead.isin([1,3,5])&m.staged]; q2=m[(m.side==s)&m.lead.isin([20,30])&~m.staged]; pr(f'   {s} staged leads<=5 position-aware: y {S3(rob_slope(q,"py",["newy"]))} x {S3(rob_slope(q,"px",["newx"]))}; G2c natural leads 20-30: y {S3(rob_slope(q2,"py",["newy"]))} x {S3(rob_slope(q2,"px",["newx"]))}')
    v=va.m.copy(); v[['px','py']]=pred(hs,va); v=v[(v.kind=='base')&(v.lead<=5)]; ER[n]=v.assign(e=np.hypot(v.px-v.tx,v.py-v.ty))
    pr(f'G3 unshifted error px, leads <= 5: '+' '.join(f'{s} {ER[n][ER[n].side==s].e.median():.2f}' for s in 'LR')+(f'; minus no shift, paired: '+' '.join(f'{s} {S3(boot(ER[n].assign(z=ER[n].e-ER["no shift"].e)[lambda q:q.side==s],"z","ep"))}' for s in 'LR') if n!='no shift' else ''))
(OUT/'gate.txt').write_text('\n'.join(L))
