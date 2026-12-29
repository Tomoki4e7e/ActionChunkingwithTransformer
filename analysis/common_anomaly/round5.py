"""README part 4.  round4.py dev | round4.py confirm <variant>"""
import sys; from pathlib import Path; import numpy as np,pandas as pd; OWN=Path(__file__).resolve().parent; R=OWN.parents[1]
GR={'joints_L':range(0,7),'joints_R':range(9,16),'torque_L':range(18,27),'torque_R':range(27,36),'touch_R':range(36,126),'touch_L':range(126,216)}; X={f.stem:dict(np.load(f)) for f in (OWN/'cache/p216').glob('*.npz')}; emp={f.stem[5:] for f in (OWN/'cache/score_raw').glob('emp__*')}; X={k:v for k,v in X.items() if k[6:] not in emp}; D=[k for k in X if k.startswith('demo')]; FLO={}
def base(x,ki,k):       # list of (channel, expected change e, measured change m, valid)
    P=x['P'][:,ki].astype(np.float32); T=len(P); q=np.maximum(np.arange(T)-k,0); E_=P[q]; M_=x['x']; o={}
    for c,g in GR.items():
        g=list(g)
        for nm,b in (('start',np.repeat(M_[:5].mean(0)[None],T,0)),('made',M_[q])): o[c+'/'+nm]=(E_[:,g]-b[:,g],M_[:,g]-b[:,g])
    return o
def short(x,ki,k):
    o={}
    for c,(e,m) in base(x,ki,k).items(): n=np.linalg.norm(e,axis=1); a=((e-m)*e).sum(1)/(n+1e-6)/(n+FLO[k][c]); a[:k]=0; o[c]=a
    return o
for ki,k in ((0,30),(1,49)): t=[base(X[d],ki,k) for d in D]; FLO[k]={c:np.median(np.concatenate([np.linalg.norm(b[c][0][k:],axis=1) for b in t])) for c in t[0]}
SH={(n,k):short(x,ki,k) for n,x in X.items() for ki,k in ((0,30),(1,49))}
for n in X: X[n]['name']=n
V=pd.read_csv(OWN/'out/events.csv'); H=pd.read_csv(OWN/'out/holds.csv').set_index('run'); E=pd.read_csv(OWN/'out/events_raw.csv'); sl=set(E[(E.kind=='slip')&(E['sub']=='mid')].run); tri=lambda r:'m4r2_trial' in r
def end(S):
    c=(S<.025).all(1); i=np.flatnonzero(c)
    if not len(i): return len(S)
    e=np.flatnonzero(~c[i[0]:]); return i[0]+(e[0] if len(e) else len(S)-i[0])
ALL=list(FLO[30])
from scipy.ndimage import minimum_filter1d
QN={}
def low(v,n): return minimum_filter1d(np.r_[np.full(n,-9.),v],n,origin=(n-1)//2)[n:]      # minimum of the last n steps
def run(x,var):
    k,n=map(int,var.split('/'))
    if (k,n) not in QN: QN[k,n]={c:max(np.quantile(np.concatenate([low(SH[d,k][c],n)[:end(X[d]['S'])] for d in D]),.99),.1) for c in ALL}
    return np.max([low(SH[x['name'],k][c],n)/QN[k,n][c] for c in ALL],0)
def alarm(v,th):
    a=np.zeros(len(v),bool); on=False; u=d=0
    for t,x in enumerate(v):
        u=u+1 if x>th else 0; d=d+1 if x<=th else 0
        on=True if not on and u>=3 else False if on and d>=5 else on; a[t]=on
    return a
VAR=[f'{k}/{n}' for k in (30,49) for n in (5,8,12)]
def test(var,keep):
    S={d:run(X[d],var) for d in D}; th=np.quantile([S[d][:end(X[d]['S'])].max() for d in D],.9); res={}; AL={}
    f=lambda r:AL.setdefault(r,alarm(run(X['real__'+r],var),th))
    for n,ks in (('missR',['miss R']),('missL',['miss L']),('slip',['slip','slip (dressed)']),('heel',['heel','heel (unsure)'] if keep=='dev' else ['heel'])):
        g=V[V.kind.isin(ks)&(V.run.map(tri)==(keep!='dev'))]; k=[]; new=[]
        for e in g.itertuples():
            a=f(e.run)[e.t:min(e.t+(150 if n=='heel' else 40),e.end)]; k.append(a.any()); new.append(a.any() and not f(e.run)[max(0,e.t-1)])
        res[n]=(sum(k),len(k),sum(new))
    N=[r for r in H.index if H.outcome[r]=='dressed' and H.L[r]=='grasp' and H.R[r]=='grasp' and r not in sl and H.held[r]<=200 and tri(r)==(keep!='dev')]; fa=[f(r)[:end(X['real__'+r]['S'])] for r in N]; res['false']=(sum(a.any() for a in fa),len(fa)); res['steps']=np.concatenate(fa).mean(); return res,th,f,N
def show(v,r,th): print(f'{v:15s} th {th:.2f} | '+', '.join(f'{k} {r[k][0]}/{r[k][1]} (newly on {r[k][2]})' for k in ('missR','missL','slip','heel'))+f" | false runs {r['false'][0]}/{r['false'][1]}, steps {r['steps']:.1%}")
if __name__=='__main__':
    if sys.argv[1]=='dev':
        for v in VAR: r,th,_,_=test(v,'dev'); show(v,r,th)
    else:
        v=sys.argv[2]; r,th,f,N=test(v,'confirm'); show(v,r,th); at=pd.read_csv(R/'analysis/real_1224/regrasp/attempts.csv'); at=at[at.src=='1224'].sort_values('n'); back=[];stay=[]
        for (q,s),g in at.groupby(['run','side']):
            l=g.label.tolist(); 
            for i,c in enumerate(g.itertuples()):
                a=f(q)
                if c.label in('empty','none') and c.open-c.close>8: stay.append(a[c.close+5:c.open].mean())
                if i and c.label=='grasp' and l[i-1] in('empty','none') and c.open-c.close>25 and a[l and g.close.iloc[i-1]:c.close].any(): back.append(not a[c.close+20:c.close+25].any())
        print('back to normal 20 steps after a held re-close',sum(back),'/',len(back),'| share of the empty-closed steps flagged %.0f%% (%d closes)'%(100*np.mean(stay),len(stay)))
