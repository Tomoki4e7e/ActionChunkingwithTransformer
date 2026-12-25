"""A: follow slope of ④ on shifted unseen demos (README) -> out/slope.csv, slope.txt"""
from common import *
import torch; torch.set_num_threads(4)
from regrasp_reach_eval import Planner
from scene_shift import SceneShift,SceneShiftConfig
from diagnose import closes
P=Planner(CK,'cuda'); n=P.model
while not hasattr(n,'transformer'): n=n.model
HIDE=[False]; n.input_proj_robot_state.register_forward_hook(lambda m,i,o:o*0 if HIDE[0] else o)
SS=SceneShift(SceneShiftConfig(),DATA); SH=[(0,8),(0,-8),(0,16),(0,-16),(6,0),(-6,0),(12,0),(-12,0)]
def run(S,I,hide=False):
    HIDE[0]=hide; o=np.concatenate([P(S[a:a+32],I[a:a+32])[...,:18] for a in range(0,len(S),32)]); HIDE[0]=False; return o
rows=[]
for sp in ('test','eval'):
    for e in episodes(sp):
        S=e['S']; base=S[:5].mean(0)
        for s in 'LR':
            c=closes(S.astype(float),s); jobs=[]
            if c and c[0][2]=='grasp': jobs+=[('first',c[0][0],l) for l in (45,30,20,10,5,1) if c[0][0]-l>=0]
            for a,b in zip(c,c[1:]):
                if a[2]!='grasp' and b[2]=='grasp': jobs+=[('reopened',b[0],l) for l in (45,30,20,10,5,1) if b[0]-l>=a[1]]
            for kind,k,l in jobs:
                t=k-l; x=S[t]; im=np.ascontiguousarray(e['img'](t)); mk=e['masks'](t); hold=[a for a,g in (('left',7),('right',16)) if x[g]<SS.threshold and a!=SD[s]]
                xs=[x]; ims=[im]
                for d in SH:
                    y,_=SS.relabel(x,np.zeros((1,216),np.float32),np.array(d,float),hold,{}); xs.append(y); ims.append(SS.edit(im,mk,np.array(d,float),hold)[0])
                own=[x]+[x.copy() for _ in SH]
                for y,d in zip(own[1:],SH): y[ARM[s]]+=K[s]@np.array(d,float)
                def neu(v): v=v.copy(); v[36:]=base[36:]; return v
                N=[neu(v) for v in xs]; X=[x]*len(SH)
                cond=dict(full=(xs,ims,0),image=([x]*9,ims,0),state=(xs,[im]*9,0),touch0=(N,ims,0),arm0=(xs,ims,1),both0=(N,ims,1),own=(own,[im]*9,0))
                o=run(sum([list(v[0]) for v in cond.values() if not v[2]],[]),sum([v[1] for v in cond.values() if not v[2]],[])); h=run(sum([list(v[0]) for v in cond.values() if v[2]],[]),sum([v[1] for v in cond.values() if v[2]],[]),True); i=[0,0]
                for q,v in cond.items():
                    z=(h if v[2] else o)[i[v[2]]:i[v[2]]+9]; i[v[2]]+=9; p=px(s,z[:,l-1]); u=px(s,z[:,min(l+4,49)]); r=dict(ep=e['name'],side=s,kind=kind,lead=l,cond=q,other_holds=bool(hold))
                    for ax,ix in (('y',[1,2,3,4]),('x',[5,6,7,8])):
                        j=1 if ax=='y' else 0; dd=np.array([SH[m-1][j] for m in ix],float); r[f'slope_{ax}']=dd@(p[ix,j]-p[0,j])/(dd@dd); r[f'late_{ax}']=dd@(u[ix,j]-u[0,j])/(dd@dd)
                    rows.append(dict(r,err=np.hypot(*(p[0]-px(s,S[k])))))
d=pd.DataFrame(rows); d.to_csv(OUT/'slope.csv',index=False,float_format='%.4g'); L=[]
def pr(x): print(x); L.append(str(x))
pr(f'cases first {d[(d.cond=="full")&(d.kind=="first")].groupby(["side","lead"]).size().to_dict()} reopened {d[(d.cond=="full")&(d.kind=="reopened")].groupby(["side","lead"]).size().to_dict()}')
f=lambda g,c:'%5.2f [%5.2f,%5.2f]'%boot(g,c,'ep')
for ax in 'yx':
    pr(f'== slope {ax} at the closing step, median [95 %]')
    for (kd,s),g in d.groupby(['kind','side']):
        for q in ('full','image','state','touch0','arm0','both0','own'): pr(f'{kd:9s}{s} {q:7s}'+' '.join(f'l{l}:'+f(g[(g.cond==q)&(g.lead==l)],f'slope_{ax}') for l in (45,30,20,10,5,1)))
pr('== late (5 steps after the closing step), full'); 
for (kd,s),g in d[d.cond=='full'].groupby(['kind','side']): pr(f'{kd:9s}{s} '+' '.join(f'l{l}: y {g[g.lead==l].late_y.median():.2f} x {g[g.lead==l].late_x.median():.2f}' for l in (45,30,20,10,5,1)))
pr('== paired: hiding minus full, slope y, leads <= 10')
w=d[d.lead<=10].pivot_table(index=['ep','side','kind','lead'],columns='cond',values='slope_y').reset_index()
for (kd,s),g in w.groupby(['kind','side']): pr(f'{kd}{s} n {len(g)} '+' '.join(q+' '+f(g.assign(z=g[q]-g.full),'z') for q in ('image','touch0','arm0','both0')))
(OUT/'slope.txt').write_text('\n'.join(L))
