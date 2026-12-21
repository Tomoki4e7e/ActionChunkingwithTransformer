import numpy as np, pandas as pd
m=pd.read_csv('metrics.csv',keep_default_na=False,na_values=['']); d=pd.read_csv('direction.csv',keep_default_na=False,na_values=['']); x=pd.read_csv('extra.csv',keep_default_na=False,na_values=[''])
a=m.merge(d,on=['run','kind','side']).merge(x,on=['run','kind','side'],how='left')
c=['same_raw10','same_cmd','same_raw10_first','same_cmd_first','half_raw10','half_cmd','same_travel_ratio','same_back49','same_dist','same_div_ratio','same_div_arm_pre','same_div_arm_post','same_gap_arm_pre','same_gap_arm_post','same_div_grip_pre','same_div_grip_post','same_gap_grip_pre','same_gap_grip_post','tac10','tq10','other_raw10','other_cmd']
g=a[a.kind.isin(['slip_mid','slip_end','null','synthetic','early'])].groupby('kind')
print(g[c].median().round(2).T.to_string())
for k in ('slip_mid','synthetic','early','null','slip_end'):
    q=a[a.kind==k]; print(k,len(q),'cmd/raw10',round((q.same_cmd/q.same_raw10).median(),2),'travel<.5',(q.same_travel_ratio<.5).sum(),'range',q.same_travel_ratio.min(),q.same_travel_ratio.max(),'raw reach',(q.same_raw10_first>=0).sum(),'cmd reach',(q.same_cmd_first>=0).sum(), 'back49/dist>.3',(q.same_back49/q.same_dist>.3).sum())
q=a[a.kind=='slip_mid']; n=a[a.kind=='null']
p=q.apply(lambda r:(n[n.side==r.side].same_raw10<r.same_raw10).mean(),axis=1); print(dict(zip(q.run.str[-9:],p.round(2)))) 
