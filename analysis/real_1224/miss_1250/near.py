"""Paths of the right hand (mm) aligned at the first right close: day v evening (all 8 / OLD 4) at 12.5 cm; and nearest matches: evening v 10 cm day runs with the same opening height."""
import sys; from pathlib import Path
H=Path(__file__).resolve().parent; sys.path[:0]=[str(H.parent/'ensemble_cause')]
from common import *; H=Path(__file__).resolve().parent; f=pd.read_csv(H/'feats.csv'); f=f[f.src!='demo']; P={}
c=[f'observed_{i}' for i in range(18)]
for r in f[f.pos==12.5].itertuples(): S=pd.read_csv(R/f'output/online/eval_m4r2bin_{r.run}/inference.csv',usecols=c)[c].to_numpy(); P[r.run]=(pos(S[:,RA]),pos(S[:,:7],'L'),int(r.close),r.src)
o=[]
for nm,al in(('from the start',0),('to the close',1)):
    for k in((0,20,40,60,80,100,120,140) if not al else (-60,-40,-30,-20,-10,0)):
        v={s:np.array([np.r_[q[0][k+(q[2] if al else 0)],q[1][k+(q[2] if al else 0)]] for r,q in P.items() if q[3]==s[:3] and (len(s)==3 or r.startswith('old'))]) for s in('day','eve','eve_old')}; o.append(f'{nm} {k:4d} | R x,y,z day {v["day"].mean(0)[:3].round(0)} sd {v["day"].std(0)[:3].round(0)} eve {v["eve"].mean(0)[:3].round(0)} old4 {v["eve_old"].mean(0)[:3].round(0)} | L day {v["day"].mean(0)[3:].round(0)} eve {v["eve"].mean(0)[3:].round(0)}')
q=f[f.s_yl.between(28.5,33.3)]; o.append('runs whose opening is as high as in the evening 12.5 cm runs (left end 28.5-33.3 px): '+' '.join(f'{s}: {int(g.lab.isin(["empty","none"]).sum())}/{len(g)}' for s,g in q.groupby('src')))
o.append(q[['run','s_yl','s_yr','x','y','z','hy','rely','lab']].round(1).to_string())
t='\n'.join(o); print(t); (H/'near.txt').write_text(t+'\n')
