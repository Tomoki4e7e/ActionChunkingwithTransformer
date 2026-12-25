"""compact table of the simulations and paired (same demo) differences -> printed"""
from v2 import *
from rules_v2 import base
pd.set_option('display.width',250,'display.max_columns',60,'display.max_rows',300)
d=pd.read_csv(OUT2/'lagsim.csv'); d['b']=d.rule.map(base); s=pd.read_csv(OUT2/'selfclose.csv') if (OUT2/'selfclose.csv').is_file() else None; o=[]
for b,x in d.groupby('b',sort=False):
    r=dict(rule=b)
    for sc in ('approach','pull'): y=x[x.sc==sc]; r[sc]=y.groupby('rule',sort=False).reached.sum().tolist(); r[sc+'_way']=y.frac.mean()
    r.update(jump_max=x.groupby('rule',sort=False).jump.max().round(1).tolist(),jump_med=x.jump.median(),j95=x.j95.median(),old=100*(x.avg+x.b3+x.b4).mean(),new=100*(x.a0+x.b1).mean())
    if s is not None:
        z=s[s.rule.map(base)==b]; g=lambda m,f:[int(f(v[v['mode']==m]).sum()) for _,v in z.groupby('rule',sort=False)]
        r.update(closes45=g('ctrl',lambda v:v.own_close<=20),delay=[float(v[v['mode']=='ctrl'].own_close.median()) for _,v in z.groupby('rule',sort=False)],miss_open=g('miss',lambda v:(v.open>=0)&(v.open<=20)),wrong_open=g('ctrl',lambda v:v.open>=0),step_max=z.step_max.max())
    o.append(r)
print(pd.DataFrame(o).round(2).to_string(index=False)); print('\npaired differences over the demos (mean over seeds), bootstrap 95 %: share of the way / 95 % arm step / largest arm step')
def pair(a,b):
    for sc in ('approach','pull'):
        t=[]
        for v in ('frac','j95','jump'): P=d[d.sc==sc].pivot_table(index='ep',columns='b',values=v); q=(P[a]-P[b]).values; g=np.random.default_rng(0).integers(0,len(q),(2000,len(q))); m=q[g].mean(1); t.append(f'{q.mean():+.2f} [{np.percentile(m,2.5):+.2f}, {np.percentile(m,97.5):+.2f}]')
        print(f'{a} - {b}, {sc}:','  '.join(t))
P='R1-IQL-B'
for m in (' MASK',''):
    for x in ('','-c0.03'): pair(f'{P}{x} removed{m}',f'{P}{x} kept{m}')
    for k in ('kept','removed'):
        for l in ('0.01','0.03','0.1'): pair(f'{P}-c{l} {k}{m}',f'{P} {k}{m}')
for k in ('kept','removed'): [pair(f'{P}-c{l}arm {k}',f'{P} {k}') for l in ('0.01','0.03','0.1')]; pair(f'{P}-c0.03 {k}',f'GREEDY {k}'); pair(f'{P}-c0.03 {k}',f'R1-MC-B-c0.03 {k}')
for a in (f'{P} removed',f'{P}-c0.03 removed',f'{P} removed MASK',f'{P}-c0.03 removed MASK'): [pair(a,b) for b in ('avg','LOS removed MASK','RND removed')]
