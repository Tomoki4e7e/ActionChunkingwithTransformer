"""D/E の目視用: 1回目の3ステップ前 / 2回目の3ステップ前 / 最後の閉じ直しの3ステップ前"""
import cv2,numpy as np,pandas as pd; from pathlib import Path; cv2.setNumThreads(2)
ME=Path(__file__).resolve().parent; R=ME.parents[1]/'output/online'; Q=pd.read_csv(ME/'out/cycles.csv'); rows=[]
f=Q[Q.n==1]; rs=[r for r in f[f.miss].run if (Q.run==r).sum()>2]; rs=sorted(rs,key=lambda r:float(r.split('cm')[0].split('_')[-1]))[::2][:12]
for r in rs:
    g=Q[Q.run==r].sort_values('n'); row=[]
    for x in (g.iloc[0],g.iloc[1],g.iloc[len(g)//2],g.iloc[-1]):
        t=int(x.close)-3; im=cv2.imread(str(R/r/'inputs'/f'{t:06d}.png')); v=cv2.resize(cv2.convertScaleAbs(im[0:100,80:240],alpha=1.5,beta=15),None,fx=2.2,fy=2.2)
        if x.oxl==x.oxl: cv2.line(v,(int((x.oxl-80)*2.2),int(x.oyl*2.2)),(int((x.oxr-80)*2.2),int(x.oyr*2.2)),(0,255,255),1)
        cv2.putText(v,f'{r[10:].replace("m4r2_trial_","")} #{int(x.n)} t{t} {"OK" if x.ok else "miss"}',(3,214),0,.5,(0,0,255),1); row.append(v)
    rows.append(np.hstack(row))
for i in range(2): cv2.imwrite(str(ME/f'out/sheetD{i}.jpg'),np.vstack(rows[i*6:i*6+6]))
