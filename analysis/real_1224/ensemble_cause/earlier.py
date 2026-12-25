"""Does the measured cycle (up while closed on nothing, back while open) repeat in earlier runs and per position? Measured positions only. -> out/earlier.txt"""
from common import *
a=at[(at.side=='R')&(at.src=='old')].sort_values(['run','n']); rows=[]
for r,g in a.groupby('run'):
    if g.label.iloc[0]!='empty': continue
    S=pd.read_csv(R/'output/online'/r/'inference.csv',usecols=[f'observed_{i}' for i in range(9,16)]).to_numpy(); m=pos(S)[:,0]; q=list(zip(g.close.astype(int),g.open.astype(int),g.label))
    for n in range(len(q)-1):
        if q[n][2]!='empty': break
        rows.append(dict(run=r,n=n+1,model=r.split('_')[1],closed=m[q[n][1]]-m[q[n][0]],open=m[q[n+1][0]]-m[q[n][1]],tc=q[n][1]-q[n][0],to=q[n+1][0]-q[n][1]))
d=pd.DataFrame(rows); o=[]
for nm,h in (('all',d),('closed <= 30 steps',d[d.tc<=30]),('closed > 30 steps',d[d.tc>30])):
    x=h.groupby('run')[['closed','open']].mean(); o.append(f'earlier runs, {nm}: {len(x)} runs, {len(h)} cycles: closed {ci(x.closed)}, open {ci(x.open)}, net {ci(x.closed+x.open)}; up while closed in {(h.closed>0).mean():.2f} of cycles; models {h.groupby("model").run.nunique().to_dict()}')
t='\n'.join(o); print(t); (ME/'out/earlier.txt').write_text(t+'\n')
