"""Contact sheets for judging, coded names and no step numbers: every 10 steps, the last 30 steps every 5. Key in key.csv (opened after judging)."""
from pathlib import Path; import cv2,numpy as np,pandas as pd
ME=Path(__file__).resolve().parent; R=ME.parents[2]; L=sorted((R/'output/online').glob('eval_m4r2bin_*avg_*')); p=np.random.default_rng(20261224).permutation(12); (ME/'sheets').mkdir(exist_ok=True); key=[]
for i,j in enumerate(p):
    f=sorted((L[j]/'inputs').glob('*.png')); T=len(f); ts=list(range(80,T-30,10))+list(range(max(T-30,80),T,5))+[T-1]; I=[cv2.resize(cv2.imread(str(f[t]))[0:150,50:270],None,fx=1.0,fy=1.0) for t in ts]
    n=10; I+= [np.zeros_like(I[0])]*(-len(I)%n)
    for k in range(0,len(I),60): b=I[k:k+60]; cv2.imwrite(str(ME/f'sheets/S{i+1:02d}_{k//60}.jpg'),np.vstack([np.hstack(b[a:a+n]) for a in range(0,len(b),n)]))
    key.append((f'S{i+1:02d}',L[j].name))
pd.DataFrame(key,columns=['id','run']).to_csv(ME/'key.csv',index=False)
