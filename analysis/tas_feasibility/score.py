import pandas as pd
s=pd.read_csv('out/agg_tas_selfclose.csv')
for q,x in s.groupby('rule'):
    r={}
    for m in ('ctrl','miss','real'):
        g=x[x['mode']==m]; r[m]=(len(g),int(((g.own_close.notna())&(g.own_close<=20)).sum()),int((g.open>=0).sum()),int(((g.open>=0)&(g.open<=20)).sum()),g.open[g.open>=0].median())
    print(q,'(n, closed, opens, opens<=20, median open step)',r,'close median',x.own_close.median(),'p90',x.own_close.quantile(.9),'step max',round(x.step_max.max(),1))
