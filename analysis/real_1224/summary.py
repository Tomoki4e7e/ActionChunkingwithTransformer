"""Outcome tables of the 50 runs -> out/summary.txt; offsets hand-opening at every close (method of ../rl_data_audit/distance.py) -> out/offsets.csv"""
import sys; from pathlib import Path; H=Path(__file__).resolve().parent; sys.path.insert(0,str(H)); from common import *
sys.path[:0]=[str(ROOT/'analysis/regrasp_attention'),str(ROOT/'analysis/rl_data_audit'),str(ROOT/'src')]
import cv2; from opening import opening; from distance import px; from scipy.stats import beta,fisher_exact
ci=lambda k,n:f'{k}/{n} ({k/n:.0%} [{0 if k==0 else beta.ppf(.025,k,n-k+1):.0%}, {1 if k==n else beta.ppf(.975,k+1,n-k):.0%}])'
d=pd.read_csv(OUT/'merged.csv'); C=pd.read_csv(OUT/'closes.csv'); C=C.merge(d[['run','outcome','pos','k']].rename(columns={'pos':'p'}),on='run')
old=pd.read_csv(ROOT/'analysis/rl_data_audit/out/distance.csv'); ref={s:g[(g.label=='grasp')&~g.staged][['ox','oy']].median() for s,g in old.groupby('side')}; rows=[]
for r in C.itertuples():
    p=ONLINE/f'eval_{r.run}'; S=pd.read_csv(p/'inference.csv',usecols=[f'observed_{i}' for i in range(18)])[[f'observed_{i}' for i in range(18)]].to_numpy() if not rows or rows[-1]['run']!=r.run else S
    o=opening(cv2.imread(str(p/'inputs'/f'{max(r.close-5,0):06d}.png'))); h=px(r.side,S[r.close]); a=(np.nan,np.nan) if o is None else tuple(o[:2] if r.side=='L' else o[2:]); m=ref[r.side]
    rows.append(dict(run=r.run,pos=r.p,side=r.side,n=r.n,label=r.label,held=r.held,opened=r.open>0,ex=h[0]-a[0]-m.ox,ey=h[1]-a[1]-m.oy,hx=h[0],hy=h[1],openy=a[1]))
o=pd.DataFrame(rows); o['err']=np.hypot(o.ex,o.ey); o.to_csv(OUT/'offsets.csv',index=False,float_format='%.4g')
L=[]; pr=lambda *a:(print(*a),L.append(' '.join(map(str,a))))
stall=['m4r2bin_m4r2_trial_12.5cm_01','m4r2bin_m4r2_trial_10cm_06']; D=lambda q:int((q.outcome=='dressed').sum()); MISS=('empty','none')
pr('dressed all',ci(D(d),len(d)),'| without the 2 stalled',ci(D(d[~d.run.isin(stall)]),48),'| low-confidence dressed as not',int(((d.outcome=='dressed')&(d.conf=='high')).sum()))
for p,g in d.groupby('pos'): pr(p,ci(D(g),len(g)),g.outcome.value_counts().to_dict(),'first miss L',int(g.L1.isin(MISS).sum()),'R',int(g.R1.isin(MISS).sum()))
for s in 'LR': m=d[s+'1'].isin(MISS); pr('first',s,'miss',ci(int(m.sum()),50),'dressed after it',ci(D(d[m]),int(m.sum())),'| no miss',ci(D(d[~m]),int((~m).sum())))
m=d.L1.isin(MISS)|d.R1.isin(MISS); pr('any first miss: dressed',ci(D(d[m]),int(m.sum())),'none:',ci(D(d[~m]),int((~m).sum())))
f=C[(C.n==1)&C.label.isin(MISS)]; pr('first misses reopened',ci(int((f.open>0).sum()),len(f)),'delay',f[f.open>0].held.describe()[['min','50%','max']].to_dict())
f=C[C.label.isin(MISS)]; g=f[f.close<f['T']-60]; pr('all empty closes (>= 60 steps left) reopened',int((g.open>0).sum()),'/',len(g),'within 20',int(((g.open>0)&(g.held<=20)).sum()))
for s in 'LR':
    q=C[(C.side==s)].sort_values(['run','n']); a=[]; k=[]
    for r,g in q.groupby('run'):
        if g.label.iloc[0] not in MISS: continue
        z=g[(g.label=='grasp')&(g.held>=60)]; a.append(len(z)>0); k.append(int(z.n.iloc[0]) if len(z) else -len(g))
    pr('after a first miss,',s,': a hold >= 60 steps later in the run',f'{sum(a)}/{len(a)}','close number of it (negative = never, closes made)',k)
    e=q[q.n>1]; pr('  re-closes',len(e),'grasp held>=60',int(((e.label=='grasp')&(e.held>=60)).sum()),'grasp any',int((e.label=='grasp').sum()))
for s in 'LR':
    x=o[o.side==s]; x1=x[x.n==1]
    for nm,q in (('first firm',x1[(x1.label=='grasp')&(x1.held>=60)]),('first miss',x1[x1.label.isin(MISS)]),('later miss',x[(x.n>1)&x.label.isin(MISS)]),('later firm',x[(x.n>1)&(x.label=='grasp')&(x.held>=60)])):
        v=q.err.dropna(); pr(s,nm,'n',len(q),'measured',len(v),f'offset err median {v.median():.1f} px, >12 px {int((v>12).sum())}, dx {q.ex.median():.1f} dy {q.ey.median():.1f}')
pr('first right close by position: dx,dy,hand x,hand y,opening y'); pr(o[(o.side=='R')&(o.n==1)].groupby('pos')[['ex','ey','hx','hy','openy']].median().round(1).to_string())
d['bin']=np.where(d.k<=5,'1-5','6-10'); pr('order within position',{b:ci(D(g),len(g)) for b,g in d.groupby('bin')})
(OUT/'summary.txt').write_text('\n'.join(L))
