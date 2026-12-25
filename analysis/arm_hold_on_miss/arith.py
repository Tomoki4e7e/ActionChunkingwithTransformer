"""Candidate B arithmetic. Real weights (k=.01, 50 plans, oldest first) and the real BinaryGrippers."""
from common import *
import warnings; warnings.filterwarnings('ignore')
from rt_control_ACT_xela import BinaryGrippers
N=50; out=[]; say=lambda *a:(print(*a),out.append(' '.join(map(str,a))))
def ens(ch,t):              # ch[q] = plan queried at step q (N,), covering q..q+N-1
    q=np.arange(max(0,t-N+1),t+1); w=np.exp(-.01*np.arange(len(q))); return w@np.array([ch[i][t-i] for i in q])/w.sum()
def sim(L,d,after=0.,k=.01,T=220,c=60,ow=.05,thr=.035):    # close at step c; plans from c+d on open for L steps, then `after`
    ch={q:(np.r_[np.full(L,ow),np.full(N-L,after)] if q>=c+d else np.zeros(N)) for q in range(T)}
    for t in range(c+d,T):
        if ens(ch,t)>thr: return t-c
    return None
say('opening delay after the close (steps, 0.1 s; None = never). L = steps the newest plans say open (50 mm), then closed; d = first plan that knows')
say('   L:',[3,5,10,20,25,30,33,34,35,36,37,38,40,45,50])
for d in (0,3,6,10): say('d',d,[sim(L,d) for L in (3,5,10,20,25,30,33,34,35,36,37,38,40,45,50)])
full=[L for L in range(1,51) if sim(L,3)]; say('smallest L that opens at all:',full[0] if full else None)
say('steady state average width by L (mm):',{L:round(1e3*.05*sum(np.exp(-.01*(49-a)) for a in range(L))/sum(np.exp(-.01*i) for i in range(50)),1) for L in (3,10,20,30,35,40)})
# the target value itself: if the open plan is only 40 mm (less certain) instead of 50
say('open plan 40 / 45 mm, L=50, d=3:',sim(50,3,ow=.040),sim(50,3,ow=.045))
say('if the reopening threshold were 25 mm, L=50 / smallest L, d=3:',sim(50,3,thr=.025),next(L for L in range(1,51) if sim(L,3,thr=.025)))
b=BinaryGrippers(); x=np.zeros(18); b.apply(x,x)      # the real class: closed, then the L=50, d=3 average of each step
ch={q:np.full(N,.05 if q>=63 else 0.) for q in range(200)}
for t in range(60,150):
    x[7]=x[16]=ens(ch,t)
    if b.apply(x,x)[1]: say('real BinaryGrippers, L=50, d=3: opens at step',t-60); break
# arm: recorded plans until c+d-1, afterwards hold at the pose commanded when queried
rows=[]
cl=closes(); cl=cl[cl.side=='L']
for r in cl.itertuples():
    for m in ('m4','m13'):
        f=REAL/'replay'/f'{r.run}_{m}.npy'
        if not f.is_file(): continue
        P=np.load(f)
        for d in (3,6):
            for upd in ('hold','real'):
                c=r.close; ch={q:P[q][:, :7].astype(float) for q in range(max(0,c-N),c+d)}; cmd=None; tr=[]
                for t in range(c,c+61):
                    if t>=c+d and t not in ch:
                        ch[t]=np.repeat(cmd[None],N,0) if upd=='hold' else None
                    if ch.get(t) is None: break
                    q=np.array([i for i in range(t-N+1,t+1) if i in ch]); w=np.exp(-.01*np.arange(len(q)))
                    cmd=w@np.array([ch[i][t-i] for i in q])/w.sum()
                    if t==c: c0=cmd
                    tr.append(np.rad2deg(np.sqrt(((cmd-c0)**2).mean())))
                if upd=='hold': rows.append(dict(m=m,label=r.label,d=d,t10=tr[10],t20=tr[20],t38=tr[38],t60=tr[60],rec60=np.rad2deg(np.sqrt(((P[c][-1,:7]-c0)**2).mean()))))
d=pd.DataFrame(rows); d.to_csv(OUT/'arith_arm.csv',index=False,float_format='%.3g')
say('\narm travel (rms deg, median) after the close when plans from close+d hold, older plans keep running, plain average; no_hold = where the plan made at the close ends (5 s)')
say(d.groupby(['m','label','d'])[['t10','t20','t38','t60','rec60']].median().round(2).assign(n=d.groupby(['m','label','d']).size()).rename(columns={'rec60':'no_hold'}).to_string())
(OUT/'arith.txt').write_text('\n'.join(out)+'\n')
