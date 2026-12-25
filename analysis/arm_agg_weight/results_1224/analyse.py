"""12 robot runs of 2026-12-24 22:08-22:40 JST: NEW (--arm-agg-weight .05) against OLD. Criteria: ../README.md section 3. -> out.txt, closes.csv"""
import sys; from pathlib import Path
ME=Path(__file__).resolve().parent; sys.path[:0]=[str(ME.parent),str(ME.parents[1]/'real_1224/regrasp')]
from sim import *; import table; rng=np.random.default_rng(0); ME=Path(__file__).resolve().parent
RUNS=sorted((R/'output/online').glob('eval_m4r2bin_*avg_*')); D={}; rows=[]
for p in RUNS:
    d=pd.read_csv(p/'inference.csv',usecols=c+[f'predicted_{i}' for i in range(18)]); S=d[c].to_numpy(); D[p.name]=S; x=pos(S[:,RA])[:,0]; xl=pos(S[:,:7],'L')[:,0]
    for s in 'LR':
        for n,(a,b,op,lab,nm,cs) in enumerate(table.closes(S,s),1): rows.append(dict(run=p.name[13:],new='newavg' in p.name,pos=float(p.name.split('_')[-2][:-2]),T=len(S),side=s,n=n,close=a,open=b,held=b-a,label=lab,norm=nm,cos=cs,x=(x if s=='R' else xl)[a],xo=(x if s=='R' else xl)[min(b,len(S)-1)]))
q=pd.DataFrame(rows); q.to_csv(ME/'closes.csv',index=False,float_format='%.5g')
for (r),g in q.groupby('run',sort=False): print(r,'T',g['T'].iloc[0],'| L',' '.join(f"{a.close}-{a.open}{a.label[0]}" for a in g[g.side=='L'].itertuples()),'| R',' '.join(f"{a.close}-{a.open}{a.label[0]}{a.norm/1000:.0f}" for a in g[g.side=='R'].itertuples()))
out=[]
for r,g in q[q.side=='R'].groupby('run',sort=False):
    g=g.sort_values('n').reset_index(); f=g.iloc[0]
    out.append(dict(run=r,new=f.new,pos=f.pos,first=f.label,x1=f.x,rise=f.xo-f.x,closed=f.held,next=g.x[1]-f.x if len(g)>1 else np.nan,nr=len(g)))
o=pd.DataFrame(out); print(o.round(1).to_string()); o.to_csv(ME/'first.csv',index=False)
cy=pd.read_csv(R/'analysis/real_1224/ensemble_cause/out/cycles.csv'); cy=cy[(cy.n==1)&cy.run.str.contains('12.5cm')]; hist=pd.DataFrame(dict(rise=cy.closed,next=cy.closed+cy.open)); print('12-24 day 12.5 cm',len(hist),hist.describe().loc[['mean','std']].round(1).to_string())
def diff(a,b): a,b=np.array(a),np.array(b); m=[rng.choice(a,len(a)).mean()-rng.choice(b,len(b)).mean() for _ in range(10000)]; return f'{a.mean()-b.mean():+.1f} [{np.percentile(m,2.5):+.1f},{np.percentile(m,97.5):+.1f}]'
m=o[(o['first']=='empty')]
for P in ('12.5 only','all'):
    k=m if P=='all' else m[m.pos==12.5]; N,O=k[k.new].dropna(),k[~k.new].dropna(); print(P,'n',len(N),len(O))
    for v in('rise','next'): print(' ',v,'NEW',N[v].round(1).tolist(),'OLD',O[v].round(1).tolist(),'diff same evening',diff(N[v],O[v]) if len(N) and len(O) else '','| vs day runs',diff(N[v],hist[v]) if len(N) else '','| vs both',diff(N[v],np.r_[O[v],hist[v]]) if len(N) else '')
