"""Merge outcome labels -> out/labels_v2.csv (182 natural executed post-joint_6-fix runs). Human labels are copied unchanged."""
import sys
from pathlib import Path
import pandas as pd
H=Path(__file__).resolve().parent; O=H/'out'; sys.path.insert(0,str(H.parent/'real_m4_m13_1223'))
from labels import L
a=pd.read_csv(O/'labels.csv',low_memory=False); a=a[a.j6&~a.staged]
key=pd.read_csv(O/'label_key.csv').set_index('id').run
J={}
for b in 'AB':
    for r in open(H/f'label_judged_{b}.txt'):
        i,o,c,n=r.rstrip('\n').split('|'); J[key[i]]=(i,o,c,n)
LATER={'m13r2bin_normal_10cm_01':'right_only','m13r2bin_normal_15cm_01':'both_held','m13r2bin_normal_10cm_04':'left_only'}  # later cycle, from the 12-23 notes
def conv(x):
    if x.dressed=='yes': return 'dressed'
    if x.run in LATER: return LATER[x.run]
    l,r=x.L1 in('firm','shallow'),x.R1 in('firm','shallow'); return 'both_held' if l and r else 'left_only' if l else 'right_only' if r else 'fail'
D={'eval_'+x.run:(conv(x),'low' if x.uncertain else 'high',f'12-23 original: {x.dressed} L1={x.L1} R1={x.R1}; {x.note}') for x in L.itertuples()}
rows=[]
for x in a.itertuples():
    if x.label_src=='human': v=(x.outcome,'high','human','')
    elif x.run in D: v=(D[x.run][0],D[x.run][1],'image_judged_1223',D[x.run][2])
    else: i,o,c,n=J[x.run]; v=(o,c,'image_judged_new',f'{i} {n}'.strip())
    rows.append((x.run,*v,x.date,x.firstL,x.firstR,x.steps))
v=pd.DataFrame(rows,columns='run outcome confidence source note date firstL firstR steps'.split())
v[['run','outcome','confidence','source','note']].to_csv(O/'labels_v2.csv',index=False)
v['fam']=v.run.str.replace(r'_[\d.]+cm.*$','',regex=True).str[5:]; v['pos']=v.run.str.extract(r'_([\d.]+)cm')[0].astype(float)
C=['dressed','both_held','right_only','left_only','fail','unclear']
pd.set_option('display.width',220); print(len(v),v.source.value_counts().to_dict())
for g in (['source'],['date','fam'],['pos']): print(v.groupby(g).outcome.value_counts().unstack(fill_value=0).reindex(columns=C,fill_value=0).assign(n=lambda d:d.sum(axis=1)).to_string(),'\n')
print(v.groupby(['source','confidence']).size())
v['touch']=v[['firstL','firstR']].apply(lambda r:'both firm' if (r=='grasp').all() else 'any first miss' if r.isin(['empty','none']).any() else 'other',axis=1)
print(pd.crosstab([v.source,v.touch],v.outcome).reindex(columns=C,fill_value=0).to_string())
