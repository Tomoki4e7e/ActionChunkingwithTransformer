"""robot runs used: natural (not staged), binary gripper after the joint_6 fix, labelled -> runs.csv"""
from pathlib import Path; import pandas as pd,json; OWN=Path(__file__).resolve().parent; R=OWN.parents[1]
a=pd.read_csv(R/'analysis/rl_data_audit/out/labels_v2.csv')[['run','outcome','confidence','source','note']]
h=pd.read_csv(R/'analysis/real_1224/human_labels.csv'); m={'★':'dressed','◎':'both_held','○':'right_only','△':'left_only','×':'fail'}
b=pd.DataFrame(dict(run='eval_m4r2bin_m4r2_trial_'+h.run,outcome=h.human.map(m),confidence='high',source='human_1224',note=h.note)); d=pd.concat([a,b]); d=d[[(R/'output/online'/r/'inference.csv').is_file() and (R/'output/online'/r/'inputs').is_dir() for r in d.run]]
def meta(r): j=json.load(open(R/'output/online'/r/'run.json')); return j.get('binary_gripper'),j.get('started')
d['binary'],d['started']=zip(*d.run.map(meta)); d.to_csv(OWN/'runs.csv',index=False); print(len(d)); print(d.groupby(['source','binary','outcome'],dropna=False).size().unstack())
