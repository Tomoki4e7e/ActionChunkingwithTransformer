"""B: ④'s planned closing position against the sock opening and the current hand on robot frames -> out/real_plan.csv, real_slope.txt"""
from common import *
import torch; torch.set_num_threads(4)
sys.path.insert(0,str(R/'analysis/regrasp_attention')); from opening import opening
from regrasp_reach_eval import Planner
from diagnose import closes
P=Planner(CK,'cuda'); LE=(30,20,10,5,1); end=lambda o,s:np.full(2,np.nan) if o is None else np.array(o[:2] if s=='L' else o[2:])
l=pd.read_csv(AUD/'labels.csv'); c=pd.read_csv(AUD/'closes_all.csv').merge(l[['run','staged','j6','binary']],on='run'); c=c[c.j6].sort_values(['run','side','n']); c['pl']=c.groupby(['run','side']).label.shift(1); c['po']=c.groupby(['run','side']).open.shift(1)
rows=[]
def add(S,img,s,k,lo,meta):
    js=[(k-a,a) for a in LE if k-a>=lo and k-a>=0]
    if not js: return
    I=[img(t) for t,_ in js]; o=P([S[t] for t,_ in js],I)[...,:18]
    for (t,a),im,p in zip(js,I,o):
        e=end(opening(cv2.cvtColor(np.ascontiguousarray(im),cv2.COLOR_RGB2BGR)),s); q=px(s,p[a-1]); h=px(s,S[t]); g=px(s,S[k]); rows.append(dict(meta,side=s,lead=a,ox=e[0],oy=e[1],px=q[0],py=q[1],hx=h[0],hy=h[1],gx=g[0],gy=g[1]))
for r,g in c.groupby('run'):
    S=real_state(r); im=lambda t:cv2.cvtColor(real_img(r,t),cv2.COLOR_BGR2RGB)
    for x in g.itertuples():
        if x.n==1: add(S,im,x.side,x.close,0,dict(run=r,src='robot',kind='first',staged=x.staged,label=x.label,n=1))
        elif x.pl in ('empty','none') and x.po>0: add(S,im,x.side,x.close,int(x.po),dict(run=r,src='robot',kind='reopened',staged=x.staged,label=x.label,n=x.n))
for sp in ('test','eval'):
    for e in episodes(sp):
        for s in 'LR':
            q=closes(e['S'].astype(float),s)
            if q and q[0][2]=='grasp': add(e['S'],e['img'],s,q[0][0],0,dict(run=e['name'],src='demo',kind='first',staged=False,label='grasp',n=1))
            for a,b in zip(q,q[1:]):
                if a[2]!='grasp' and b[2]=='grasp': add(e['S'],e['img'],s,b[0],a[1],dict(run=e['name'],src='demo',kind='reopened',staged=False,label='grasp',n=2))
d=pd.DataFrame(rows); d.to_csv(OUT/'real_plan.csv',index=False,float_format='%.5g'); L=[]
def pr(x): print(x); L.append(str(x))
def reg(g,y,ax,n=1000):
    g=g[[f'o{ax}',f'h{ax}',f'{y}{ax}','run','n']].dropna(); 
    if g.run.nunique()<8: return f'n {len(g)} too few'
    g=g.assign(w=1/g.groupby('run').n.transform('size')); f=lambda q:np.linalg.lstsq(np.c_[q[f'o{ax}'],q[f'h{ax}'],np.ones(len(q))]*np.sqrt(q.w.values)[:,None],q[f'{y}{ax}']*np.sqrt(q.w),rcond=None)[0][:2]
    b=f(g); G=[x for _,x in g.groupby('run')]; r=np.random.default_rng(0); v=np.array([f(pd.concat([G[i] for i in r.integers(0,len(G),len(G))])) for _ in range(n)]); lo,hi=np.percentile(v,[2.5,97.5],0); return f'opening {b[0]:5.2f} [{lo[0]:5.2f},{hi[0]:5.2f}] hand {b[1]:5.2f} [{lo[1]:5.2f},{hi[1]:5.2f}] (n {len(g)}, runs {len(G)}, corr o-h {g[f"o{ax}"].corr(g[f"h{ax}"]):.2f})'
for src,kind in (('demo','first'),('robot','first'),('robot','reopened')):
    for ax in 'yx':
        for s in 'LR':
            for a in (20,10,5,1):
                g=d[(d.src==src)&(d.kind==kind)&(d.side==s)&(d.lead==a)]; pr(f'{src} {kind} {ax} {s} lead {a:2d} plan: {reg(g,"p",ax)}'+(f' | true close: {reg(g,"g",ax)}' if src=='demo' else ''))
(OUT/'real_slope.txt').write_text('\n'.join(L))
