"""④の計画（各ステップ50本先、18次元）を、記録した入力から作り直す（実機74試行と教示の右手が空振りした試行）-> SP/plans/<run>.npz（使い終わったら消す）"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path
ME=Path(__file__).resolve().parent; R=ME.parents[1]; SP=Path(sys.argv[1]); sys.path[:0]=[str(R/'src'),str(R/'analysis/real_1224/ensemble_cause')]
import numpy as np,pandas as pd,cv2; cv2.setNumThreads(2)
from regrasp_reach_eval import Planner; from replay import CK
pl=Planner(CK,'cuda:0'); X=pd.read_csv(ME/'out/errors.csv')
for r in sorted(X.run.unique()):
    f=SP/f'plans/{r}.npz'
    if f.exists(): continue
    p=R/'output/online'/r; d=pd.read_csv(p/'inference.csv',usecols=[f'observed_{i}' for i in range(216)]+['step']); S=d[[f'observed_{i}' for i in range(216)]].to_numpy(np.float32); o=[]
    for a in range(0,len(S),64): o.append(pl(list(S[a:a+64]),[cv2.cvtColor(cv2.imread(str(p/'inputs'/f'{int(s):06d}.png')),cv2.COLOR_BGR2RGB) for s in d.step[a:a+64]])[...,:18].astype(np.float32))
    np.savez(f,C=np.concatenate(o)); print(r,len(S),flush=True)
