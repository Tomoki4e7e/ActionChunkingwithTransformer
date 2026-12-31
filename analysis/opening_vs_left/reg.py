"""3 回帰: 右手の高さ ~ 左手の高さ + 履き口の右端（mm/mm）-> out/reg.txt"""
from pathlib import Path; import numpy as np,pandas as pd
O=Path(__file__).resolve().parent; A=O.parent; rng=np.random.default_rng(0); out=[]; say=lambda s:(print(s),out.append(s))
F=pd.read_csv(A/'first_grasp_error/out/first2.csv'); D=pd.read_csv(A/'first_grasp_error/out/demo.csv'); C=pd.read_csv(A/'regrasp_error_causes/out/cycles2.csv'); C=C[(C.n>1)&C.prevmiss].rename(columns=dict(hx='hand',left_mm='left'))
F['mid']=F[['aimx30','aimx20','aimx10']].mean(axis=1)
for d in (F,D,C): d['cuff']=-2.58*d.oyr
def go(n,d,y,w):
    d=d.dropna(subset=[y,'left','cuff']).reset_index(drop=True).copy()
    if w:
        for c in (y,'left','cuff'): d[c]=d[c]-d.groupby('pos')[c].transform('mean')
    f=lambda e: np.linalg.lstsq(np.c_[e[['left','cuff']],np.ones(len(e))],e[y],rcond=None)[0][:2]; g=[x for _,x in d.groupby('run')]; m=np.array([f(pd.concat([g[i] for i in rng.integers(0,len(g),len(g))])) for _ in range(400)]); b=f(d); q=np.percentile(m,[2.5,97.5],axis=0); r=np.corrcoef(d.left,d.cuff)[0,1]
    say(f'{n}{"（同じ位置の中）" if w else ""}: 左手 {b[0]:+.2f} [{q[0,0]:+.2f},{q[1,0]:+.2f}] 履き口 {b[1]:+.2f} [{q[0,1]:+.2f},{q[1,1]:+.2f}] | 左手と履き口の相関 {r:.2f}（分散の膨張 {1/(1-r*r):.1f}倍） 試行{len(g)}')
for w in (0,1):
    go('教示の人の手',D[D.ok],'hand',w); go('実機1回目の手',F,'hand',w); go('実機1回目の計画（30〜10前の平均）',F,'mid',w); go('実機 空振り後の手',C,'hand',w)
(O/'out/reg.txt').write_text('\n'.join(out)+'\n')
