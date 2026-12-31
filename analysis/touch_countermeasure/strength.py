"""依頼者の質問: 触覚の「強さ」の値の例（空把持の型を除き、冒頭20ステップの平均を引いた90個の二乗和の平方根）-> out/strength.txt"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,pandas as pd
TC=Path(__file__).resolve().parent; R=TC.parents[1]; sys.path.insert(0,str(R/'src')); from tactile_empty_pattern import EmptyPattern
P=EmptyPattern(str(R/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/tactile_empty_pattern.npz')); q=pd.read_csv(R/'analysis/real_1224/regrasp/attempts.csv',low_memory=False); q=q[(q.src=='1224')&q.label.isin(['empty','grasp'])&(q.held>=8)].sort_values('n').drop_duplicates(['run','side','label']); C=[f'observed_{i}' for i in range(216)]; o=[]; S={}
for x in q.itertuples():
    if x.run not in S: S[x.run]=pd.read_csv(R/'output/online'/x.run/'inference.csv',usecols=C)[C].to_numpy(float)
    s=S[x.run]; sl=slice(126,216) if x.side=='L' else slice(36,126); f=lambda a:np.linalg.norm(a[int(x.close)+6,sl]-a[:20,sl].mean(0)); o.append((x.side,x.label,f(s),f(P.apply(s))))
D=pd.DataFrame(o,columns=['side','label','除去前','除去後']); t=D.groupby(['side','label']).quantile([.1,.5,.9]).round(0).unstack().to_string()+'\n'+D.groupby(['side','label']).size().to_string(); print(t); (TC/'out/strength.txt').write_text(t+'\n')
