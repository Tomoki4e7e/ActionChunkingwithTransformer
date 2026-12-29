"""slip detector of ../slip_diagnosis/detect.py (unchanged thresholds) on all runs of runs.csv -> out/slips.csv; also the arm travel of each run -> out/travel.npz"""
import sys; from pathlib import Path; OWN=Path(__file__).resolve().parent; R=OWN.parents[1]; sys.path[:0]=[str(R/'analysis/slip_diagnosis')]
import numpy as np,pandas as pd; import detect; detect.PATTERN=dict(detect.PATTERN); from detect import scan; from multiprocessing import Pool
def one(r):
    S=pd.read_csv(R/'output/online'/r/'inference.csv',usecols=[f'observed_{i}' for i in range(216)]).to_numpy(np.float32); np.save(OWN/f'cache/state_{r}.npy',S)
    return [dict(run=r,T=len(S),**e) for e in scan(S)[0]] if len(S)>=100 else []
if __name__=='__main__':
    d=pd.read_csv(OWN/'runs.csv')
    with Pool(5) as p: e=sum(p.map(one,list(d.run),chunksize=8),[])
    e=pd.DataFrame(e).merge(d[['run','outcome','note']],on='run'); e.to_csv(OWN/'out/slips.csv',index=False,float_format='%.4g'); print(e[['run','T','side','onset','closed_after','both_closed_after','since_close','before','after','outcome','note']].to_string())
