"""README part 4.  round4.py dev | round4.py confirm <variant>"""
import sys; from pathlib import Path; import numpy as np,pandas as pd; OWN=Path(__file__).resolve().parent; R=OWN.parents[1]
CN=('picture','joints_L','joints_R','torque_L','torque_R','touch_L','touch_R'); X={f.stem:dict(np.load(f)) for f in (OWN/'cache/score_raw').glob('*.npz')}; D=[k for k in X if k.startswith('demo')]
V=pd.read_csv(OWN/'out/events.csv'); H=pd.read_csv(OWN/'out/holds.csv').set_index('run'); E=pd.read_csv(OWN/'out/events_raw.csv'); sl=set(E[(E.kind=='slip')&(E['sub']=='mid')].run); tri=lambda r:'m4r2_trial' in r
def end(S):
    c=(S<.025).all(1); i=np.flatnonzero(c)
    if not len(i): return len(S)
    e=np.flatnonzero(~c[i[0]:]); return i[0]+(e[0] if len(e) else len(S)-i[0])
ALL=[f'{a}_{c}' for a in 'XT' for c in CN]; Q={c:np.quantile(np.concatenate([X[d][c][:end(X[d]['S'])] for d in D]),.99) for c in ALL}
from scipy.ndimage import minimum_filter1d
QN={}
def low(v,n): return minimum_filter1d(np.r_[np.full(n,-9.),v],n,origin=(n-1)//2)[n:]      # minimum of the last n steps
def run(x,var):
    ch,n,mix=var.split('/'); n=int(n); C=[c for c in ALL if ch=='XT' or c[0]==ch]
    if (ch,n) not in QN: QN[ch,n]={c:max(np.quantile(np.concatenate([low(X[d][c],n)[:end(X[d]['S'])] for d in D]),.99),.2) for c in C}
    return np.max([low(x[c],n)/QN[ch,n][c] for c in C],0) if mix=='max' else np.sort([low(x[c],n)/QN[ch,n][c] for c in C],0)[-2:].mean(0)
def alarm(v,th):
    a=np.zeros(len(v),bool); on=False; u=d=0
    for t,x in enumerate(v):
        u=u+1 if x>th else 0; d=d+1 if x<=th else 0
        on=True if not on and u>=3 else False if on and d>=5 else on; a[t]=on
    return a
VAR=[f'{c}/{n}/{m}' for c in ('X','T','XT') for n in (1,3,5,8,12) for m in ('max','top2')]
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
