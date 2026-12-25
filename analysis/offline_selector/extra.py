"""numbers for the report: what the logs say about reopening; variety of the logged behaviour; how the arm choice jumps"""
from data import *
eps=load(); n=[e for e in eps if e['real'] and not e['staged']]; q=pd.DataFrame([dict(run=e['name'],dressed=e['dressed'],out=e['outcome'],**x,T=e['T']) for e in n for x in e['closes']]).sort_values(['run','side','n']); q['nx']=q.groupby(['run','side']).label.shift(-1); q['later']=q.groupby(['run','side']).label.transform(lambda x:[(x.values[i+1:]=='grasp').any() for i in range(len(x))])
z=q[q.label.isin(['empty','none'])]
for nm,g in (('all misses',z),('first misses',z[z.n==1])): o=g[g.open>0]; r=o[o.nx.notna()]; print(nm,len(g),'opened again',len(o),'closed again',len(r),'next close = grasp',(r.nx=='grasp').sum(),'any later grasp',o.later.sum(),'| runs',g.run.nunique(),'dressed',g.groupby('run').dressed.first().sum())
print('time closed on nothing before opening, steps 10/50/90 %',np.percentile((z.open-z.close)[z.open>0],[10,50,90]))
a=[];
for i,e in enumerate(eps):
    if e['m4'] and 'm4bin' in e['name']: a.append((np.abs(e['K'][60:-10,0,0][:,ARMS]-e['C'][60:-10][:,ARMS])).max())
print('④ plain runs: max difference avg candidate vs executed command (deg)',np.rad2deg(max(a)))
