from common import *
J=pd.DataFrame([l.rstrip('\n').split('|') for l in open(Path(__file__).parent/'label_judged.txt')],columns=['id','outcome','conf','note']).merge(pd.read_csv(OUT/'label_key.csv'),on='id'); J['run']=J.run.str[5:]
C=pd.read_csv(OUT/'closes.csv'); R=[]
for r,g in C.groupby('run'):
    d=dict(run=r,T=g['T'].iloc[0])
    for s in 'LR':
        q=g[g.side==s].sort_values('n'); d[s+'seq']=' '.join(f'{x.close}{ {"grasp":"G","empty":"e","none":"n","light":"l","short":"s"}.get(x.label,"?")}{x.held if x.open>0 else "end"}' for x in q.itertuples()); d[s+'1']=q.label.iloc[0] if len(q) else 'never'; d[s+'n']=len(q)
    R.append(d)
d=J.merge(pd.DataFrame(R),on='run'); d['pos']=d.run.str.extract(r'_([\d.]+)cm')[0].astype(float); d['k']=d.run.str.extract(r'cm_(\d+)')[0].astype(int); d=d.sort_values(['pos','k']); d.to_csv(OUT/'merged.csv',index=False)
for x in d.itertuples(): print(f'{x.pos:g}/{x.k:02d} {x.id} {x.outcome} {x.conf} T{x.T}\n   L {x.Lseq[:150]}\n   R {x.Rseq[:230]}')
print(d.groupby('pos').outcome.value_counts().unstack(fill_value=0))
