"""Per run: first closes and repeated closes of both hands (touch label = reach_set_eval.contact_label, same rule as real_m4_m13_1223/closes.py), staged flag, human / image labels, slips
-> out/closes_all.csv, out/labels.csv. Touch labels are automatic; only 'outcome' is a human (12-16) or image-read (12-23) label."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import sys,csv,io
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent/'out'; sys.path.insert(0,str(R/'src'))
from reach_set_eval import contact_label
PAT=np.load(R/'log/tactile_empty_pattern/both.npz'); a=pd.read_csv(OUT/'runs.csv'); a=a[a.execute==True].copy()
SIDES={'L':(slice(126,216),7,'left'),'R':(slice(36,126),16,'right')}; rows=[]
for p in a.run:
    S=pd.read_csv(R/f'output/online/{p}/inference.csv',usecols=[f'observed_{i}' for i in range(216)])[[f'observed_{i}' for i in range(216)]].to_numpy()
    for s,(tac,w,key) in SIDES.items():
        C=S[:,tac]-S[:5,tac].mean(0); W=S[:,w]; t,n=1,0
        while t<len(S):
            if W[t]<.025 and W[t-1]>=.025:
                op=np.flatnonzero(W[t:]>.035); end=t+int(op[0]) if len(op) else len(S); x,y=min(t+8,end-5),min(end-2,t+23)
                n+=1; rows.append(dict(run=p,side=s,n=n,close=t,open=end if len(op) else -1,held=end-t,label=contact_label(C[x:y].mean(0),PAT[f'{key}_u']) if y-x>=3 and x>t else 'short',T=len(S))); t=end
            t+=1
c=pd.DataFrame(rows); c.to_csv(OUT/'closes_all.csv',index=False)
# human labels 12-16
T=[r for r in csv.reader(io.StringIO((R/'docs/results/base_policy_trial_results.csv').read_text(encoding='cp932')))]; H={}
for r in T[7:12]:
    for j in range(10): H[f'eval_ss16kbin_base_policy_trial_{r[1]}_{j+1:02d}']={'★':'dressed','◎':'both_held','○':'right_only','△':'left_only','×':'fail'}[r[2+j]]
m=pd.read_csv(R/'analysis/real_m4_m13_1223/out/runs.csv'); M={'eval_'+x.run:{'yes':'dressed','part':'part','no':'not'}[x.dressed] for x in m.itertuples()}
for s in 'LR':
    f=c[(c.side==s)&(c.n==1)].set_index('run').label; a[f'first{s}']=a.run.map(f).fillna('never'); a[f'ncl{s}']=a.run.map(c[c.side==s].groupby('run').size()).fillna(0).astype(int)
a['outcome']=a.run.map({**H,**M}); a['label_src']=np.where(a.run.isin(H),'human',np.where(a.run.isin(M),'image','none')); a['staged']=a.run.str.contains('miss[LR]')
e=pd.read_csv(R/'analysis/slip_diagnosis/events.csv'); a['slip']=a.run.map(e.groupby('run').size()).fillna(0).astype(int)
a['j6']=a.started.str[:10]>'2026-12-14'; a.loc[a.run=='eval_tac12k_normal_5cm_01','j6']=False; print('j6 range of the overwritten run',a.loc[a.run=='eval_tac12k_normal_5cm_01',['j6_range_L','j6_range_R']].values)
a.to_csv(OUT/'labels.csv',index=False); a['fam']=a.run.str.replace(r'_[\d.]+cm.*$','',regex=True).str[5:]
def f(g):
    k=c[c.run.isin(g.run)]; q=k.sort_values(['run','side','n']); q=q.assign(nx=q.groupby(['run','side']).label.shift(-1)); q=q[q.label.isin(['empty','none'])]
    return pd.Series(dict(n=len(g),lab=(g.label_src!='none').sum(),dressed=(g.outcome=='dressed').sum(),L_miss=g.firstL.isin(['empty','none']).sum(),R_miss=g.firstR.isin(['empty','none']).sum(),any1=(g.firstL.isin(['empty','none'])|g.firstR.isin(['empty','none'])).sum(),L_grasp=(g.firstL=='grasp').sum(),R_grasp=(g.firstR=='grasp').sum(),R_never=(g.firstR=='never').sum(),light=((g.firstL=='light').sum()+(g.firstR=='light').sum()),empties=len(q),reclosed=q.nx.notna().sum(),re_grasp=(q.nx=='grasp').sum(),slips=g.slip.sum(),slip_runs=(g.slip>0).sum()))
pd.set_option('display.width',250,'display.max_rows',99); print(a.groupby(['j6','date','staged','fam','binary'],dropna=False).apply(f).to_string()); print(a.groupby(['j6','staged']).apply(f).to_string())
print(a.groupby(['label_src','outcome'],dropna=False).size()); print(len(e),'slip events',e.src.value_counts().to_dict(),'closed_after>=40:',(e[e.src=='real'].closed_after>=40).sum())
