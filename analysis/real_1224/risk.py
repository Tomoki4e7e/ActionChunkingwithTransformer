"""labels_v2, image-judged and not completed: how many could be 'just passed the heel' like 12.5cm_05/06 of 12-24? -> out/risk.csv
at risk = both hands held (touch 'grasp') at the same time for >= 30 steps AND the opening ends in the overlap of today's classes (final edge above 19 px = 12.5cm_06 + 1)."""
import sys; from common import *; sys.path[:0]=[str(ROOT/'analysis/regrasp_attention')]
import cv2; from opening import opening; A=ROOT/'analysis/rl_data_audit/out'
v=pd.read_csv(A/'labels_v2.csv'); C=pd.read_csv(A/'closes_all.csv'); print(C.columns.tolist()[:20]); print(v.groupby(['source','outcome']).size().unstack(fill_value=0)); q=v[(v.source!='human')&(v.outcome!='dressed')]; R=[]
def both(g):
    iv={s:[(x.close,x.open if x.open>0 else 10**6) for x in g[(g.side==s)&(g.label=='grasp')].itertuples()] for s in 'LR'}; return max([min(a[1],b[1])-max(a[0],b[0]) for a in iv['L'] for b in iv['R']] or [0])
for r in q.itertuples():
    p=ONLINE/r.run/'inputs'; F=sorted(p.glob('*.png'))[-10:]; o=[x for x in (opening(cv2.imread(str(f))) for f in F) if x is not None]
    R.append(dict(run=r.run,outcome=r.outcome,conf=r.confidence,source=r.source,both=both(C[C.run==r.run]),y=np.median([(x[1]+x[3])/2 for x in o]) if o else np.nan))
d=pd.DataFrame(R); d['risk']=(d.both>=30)&~(d.y>=19); d.to_csv(OUT/'risk.csv',index=False,float_format='%.1f'); print(len(d),'both held >=30',(d.both>=30).sum(),'at risk',d.risk.sum()); print(d[d.both>=30].sort_values('y').to_string()); print('low final edge but no two-hand hold',((d.y<19)&(d.both<30)).sum())
m=pd.read_csv(OUT/'compare.csv'); from scipy.stats import fisher_exact,beta
ci=lambda k,n:f'{k}/{n} ({k/n:.0%} [{beta.ppf(.025,k,n-k+1) if k else 0:.0%}, {beta.ppf(.975,k+1,n-k) if k<n else 1:.0%}])'
D=m.human=='★'; x=m.R1.isin(['empty','none']); print('human: all',ci(int(D.sum()),50),'R first miss',ci(int(D[x].sum()),int(x.sum())),'none',ci(int(D[~x].sum()),int((~x).sum())),'p',fisher_exact([[D[x].sum(),(~D[x]).sum()],[D[~x].sum(),(~D[~x]).sum()]])[1]); print(D.groupby(m.pos).sum()); s=m.run.isin(['12.5cm_01','10cm_06']); print('without stalled',ci(int(D[~s].sum()),48)); print('order',D.groupby(m.k<=5).sum()); print('L miss',m[m.L1.isin(['empty','none'])][['run','human']].values.tolist()); print(ci(33,35),ci(2,17))
print('not dressed after R miss',m[x&~D].run.tolist())
