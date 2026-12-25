"""A1-A3 of the ⑮ criteria (README stage 3b): ④ against ⑮, plans of the whole ACT.   slope_act.py infer <name> <ckpt> | slope_act.py report
Shifts keep the closing hand fixed (image + state) and move scene + holding arm; rigid and swing. p = planned hand position at the plan's own first closing step."""
import sys; from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent)); from lib import *
from scene_shift_near import NearSceneShift,NearShiftConfig,TOUCH
LIM=int(os.environ.get('LIMIT',0)); DEV=os.environ.get('DEVICE','cuda'); LE=(45,30,20,10,5,1)
SH=[('rigid',(0,-16)),('rigid',(0,-8)),('rigid',(0,8)),('rigid',(0,16))]+[(k,(v,0)) for k in ('rigid','swing') for v in (-20,-12,-6,6,12,20)]
if sys.argv[1]=='infer':
    name,ck=sys.argv[2:4]; P=Planner(ck,DEV); N=NearSceneShift(NearShiftConfig(p=1.),DATA); rows=[]; B=[]
    def flush():
        if not B: return
        Q=P([b[1] for b in B],[b[0] for b in B])[...,:18]
        for (im,x,s,m),q in zip(B,Q):
            w=q[:,W[s]]; c=np.flatnonzero(w<.025); j=int(c[0]) if len(c) else 49; h=px(s,q[j]); r=px(s,q[min(m['lead']-1,49)]); h0=px(s,x); rows.append(dict(m,side=s,px=h[0],py=h[1],step=j+1 if len(c) else 99,rx=r[0],ry=r[1],hx=h0[0],hy=h0[1],move1=np.linalg.norm(px(s,q[0])-h0)))
        B.clear()
    def add(im,x,s,**m):
        B.append((np.ascontiguousarray(im),x.astype(np.float32),s,m))
        if len(B)>=int(os.environ.get('BATCH',32)): flush()
    def case(im,mk,x,s,neutral,**m):
        add(im,x,s,kind='base',dx=0,dy=0,**m); h=hold(x,s)
        for kd,d in SH:
            N.swing=kd=='swing'; y,_=SS.relabel(x,np.zeros((1,216),np.float32),np.array(d,float),h,{}); i,_m=N.edit(np.ascontiguousarray(im),mk,np.array(d,float),h)
            if neutral is not None: y[TOUCH[SD[s]]]=neutral
            add(i,y,s,kind=kd,dx=d[0],dy=d[1],**m)
    n=0
    for sp in ('test','eval'):
        for e in episodes(sp):
            n+=1
            if LIM and n>LIM: break
            S=e['S']
            for s in 'LR':
                q=closes(S.astype(float),s); J=[]
                if q and q[0][2]=='grasp': J.append(('first',q[0][0],0))
                for a,b in zip(q,q[1:]):
                    if a[2]!='grasp' and b[2]=='grasp': J.append(('reopened',b[0],a[1]))
                for kd,k,lo in J:
                    for l in LE:
                        t=k-l
                        if t<lo: continue
                        g=px(s,S[k]); nt=S[max(k-14,lo),TOUCH[SD[s]]] if l<=10 else None; case(e['img'](t),e['masks'](t),S[t],s,nt,ep=e['name'],src='demo',phase=kd,lead=l,gx=g[0],gy=g[1])
    C=runs(); MR=masked_runs(); n=0
    for a in C[C.n==1].itertuples():
        mv=a.staged and a.side==('L' if 'missL' in a.run else 'R'); im_=a.run in MR
        if not(mv or im_): continue
        n+=1
        if LIM and n>LIM: break
        S=real_state(a.run)
        if im_:
            for l in (20,10,5,1):
                t=a.close-l
                if t>=0: case(rimg(a.run,t),MR[a.run](t),S[t],a.side,S[max(a.close-14,0),TOUCH[SD[a.side]]] if l<=10 else None,ep=a.run,src='robot',phase='first',lead=l,gx=np.nan,gy=np.nan)
        if mv:
            for l in range(1,61,2):
                t=a.close-l
                if t<0: continue
                im=rimg(a.run,t); o=end_of(im,a.side); add(im,S[t],a.side,kind='moved',dx=0,dy=0,ep=a.run,src='moved',phase='first',lead=l,gx=o[0],gy=o[1])
    flush(); pd.DataFrame(rows).to_csv(OUT/f'act_{name}.csv',index=False,float_format='%.5g'); print(name,len(rows)); sys.exit()
L=[]
def pr(x): print(x); L.append(str(x))
D={n:pd.read_csv(OUT/f'act_{n}.csv') for n in ('m4','m15')}; Z={}; key=['ep','src','phase','side','lead']
for n,d in D.items():
    b=d[d.kind=='base'].drop_duplicates(key).set_index(key); m=d[~d.kind.isin(['moved'])].copy(); k=m.set_index(key).index
    for a in 'xy': m['s'+a]=(m['p'+a].values-b.loc[k]['p'+a].values)/m['d'+a].replace(0,np.nan); m['r'+a]=(m['r'+a].values-b.loc[k]['r'+a].values)/m['d'+a].replace(0,np.nan)
    Z[n]=m
pr('== A1 unshifted, unseen demos: closing position error px (own closing step) and planned closing step - demo')
A={n:m[(m.kind=='base')&(m.src=='demo')&(m.phase=='first')].assign(e=lambda q:np.hypot(q.px-q.gx,q.py-q.gy),late=lambda q:q.step-q.lead) for n,m in Z.items()}
for s in 'LR':
    q=A['m4'][key+['e','late','step']].merge(A['m15'][key+['e','late','step']],on=key,suffixes=('4','15')); q=q[q.side==s]; q['d']=q.e15-q.e4
    for ld in ((1,5,10),(20,30),(45,)): z=q[q.lead.isin(ld)]; pr(f'{s} leads {ld}: ④ {z.e4.median():.2f} ⑮ {z.e15.median():.2f}, difference median {S3(boot(z,"d","ep"))} mean {S3(boot(z,"d","ep",np.mean))}; closing later than the demo (steps, median, closing plans) ④ {z[z.step4<99].late4.median():+.0f} ⑮ {z[z.step15<99].late15.median():+.0f}; plans without a close ④ {(z.step4==99).mean():.1%} ⑮ {(z.step15==99).mean():.1%} (n {len(z)})')
pr('== A2 slopes, median over cases [95 %]; own closing step'); mg=Z['m4'].merge(Z['m15'],on=key+['kind','dx','dy'],suffixes=('4','15'))
for src,ph in (('demo','first'),('demo','reopened'),('robot','first')):
    for s in 'LR':
        for nm,a,f in (('vertical','y',lambda q:q[q.dy!=0]),('lateral rigid <=12','x',lambda q:q[(q.kind=='rigid')&q.dx.abs().between(1,12)]),('lateral swing <=12','x',lambda q:q[(q.kind=='swing')&q.dx.abs().between(1,12)]),('lateral 20','x',lambda q:q[q.dx.abs()==20])):
            z=f(mg[(mg.src==src)&(mg.phase==ph)&(mg.side==s)]); z=z.assign(d=z[f's{a}15']-z[f's{a}4']); o=[]
            for l in LE:
                y=z[z.lead==l]
                if len(y): o.append(f'l{l} {y[f"s{a}4"].median():.2f}>{y[f"s{a}15"].median():.2f}')
            y=z[z.lead<=10]
            if len(y): pr(f'{src} {ph} {s} {nm}: '+' '.join(o)+f' | leads<=10 ④ {S3(boot(y,f"s{a}4","ep"))} ⑮ {S3(boot(y,f"s{a}15","ep"))} difference {S3(boot(y,"d","ep"))} (cases {y[["ep","lead"]].drop_duplicates().shape[0]})')
pr('== at the recorded closing step instead (as ../slope.py), demos first, leads <= 10')
for s in 'LR': pr(f'{s} '+' '.join(f'{n}: y {S3(boot(m[(m.src=="demo")&(m.phase=="first")&(m.side==s)&(m.lead<=10)&(m.dy!=0)],"ry","ep"))} x {S3(boot(m[(m.src=="demo")&(m.phase=="first")&(m.side==s)&(m.lead<=10)&m.dx.abs().between(1,12)],"rx","ep"))};' for n,m in Z.items()))
pr('== does the plan close before it has arrived? shifted demos, leads <= 10: planned close at step (median) and first-step motion px')
for n,m in Z.items(): z=m[(m.src=='demo')&(m.phase=='first')&(m.lead<=10)]; pr(f'{n}: '+' '.join(f'|d| {a}: step {g[g.step<99].step.median():.0f} none {(g.step==99).mean():.0%} first step {g.move1.median():.2f} px;' for a,g in z.groupby(np.maximum(z.dx.abs(),z.dy.abs()))))
pr('== A3 really moved socks, within-run change of the planned closing position per px of the opening')
for n,d in D.items():
    d=d[d.kind=='moved']; r=pd.DataFrame([dict(run=k,side=g.side.iloc[0],**{f'd{c}':g[g.lead<=8][c].median()-g[g.lead.between(40,60)][c].median() for c in ('gx','gy','px','py')}) for k,g in d.groupby('ep')])
    pr(f'{n}: L lateral {S3(rob_slope(r[r.side=="L"],"dpx",["dgx"],"run"))} (n {(r.side=="L").sum()}) R vertical {S3(rob_slope(r[r.side=="R"],"dpy",["dgy"],"run"))} (n {(r.side=="R").sum()})')
(OUT/'act_compare.txt').write_text('\n'.join(L))
