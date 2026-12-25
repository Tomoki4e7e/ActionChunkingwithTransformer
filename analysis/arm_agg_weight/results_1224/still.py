"""Longest time both arms stand still. still = in a window of 49 steps (5 s) every hand position stays within r mm (box diagonal of x,y,z, both hands). Reported for r=5 and 10; plus hand height profile."""
import sys; from pathlib import Path
ME=Path(__file__).resolve().parent; sys.path[:0]=[str(ME.parent),str(ME.parents[1]/'real_1224/regrasp')]
from sim import *
for p in sorted((R/'output/online').glob('eval_m4r2bin_*avg_*')):
    S=pd.read_csv(p/'inference.csv',usecols=c)[c].to_numpy(); X=np.c_[pos(S[:,RA]),pos(S[:,:7],'L')]; T=len(S); W=49; o=[]
    dg=np.array([max(np.linalg.norm(np.ptp(X[t:t+W,i:i+3],0)) for i in(0,3)) for t in range(T-W)])
    for r in(5,10,15):
        s=dg<r; seg=[];a=None
        for t in range(len(s)+1):
            v=t<len(s) and s[t]
            if v and a is None:a=t
            if not v and a is not None: seg.append((a,t-1+W));a=None
        o.append(f'r{r}: '+(' '.join(f'{a}-{b}' for a,b in seg) or '-'))
    print(p.name[13:],T,'|',' | '.join(o),'| xR every 100:',(X[::100,0]).round().astype(int).tolist())
