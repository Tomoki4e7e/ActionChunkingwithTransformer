"""12-29の8本を、既存の table.py と同じ規則で閉じごとの表にする -> out/attempts_1229.csv"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path
ME=Path(__file__).resolve().parent; R=ME.parents[1]; sys.path.insert(0,str(R/'analysis/real_1224/regrasp'))
import table as T, pandas as pd, re, cv2
for p in sorted((R/'output/online').glob('eval_m4hs*')):
    S=pd.read_csv(p/'inference.csv',usecols=[f'observed_{i}' for i in range(216)])[[f'observed_{i}' for i in range(216)]].to_numpy()
    T.add('1229',p.name,12.5,S,lambda t,p=p: cv2.imread(str(p/'inputs'/f'{t:06d}.png')),None)
d=pd.DataFrame(T.rows); d.to_csv(ME/'out/attempts_1229.csv',index=False,float_format='%.5g')
print(d[['run','side','n','close','open','label','cos','norm','px_','py_','pz_','hx','hy','oyr','other_label','since']].to_string())
