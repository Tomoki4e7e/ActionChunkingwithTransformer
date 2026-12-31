"""合否と比較 -> out/score.txt"""
from pathlib import Path
TP=Path(__file__).resolve().parent; s_=(TP.parent/'arm_touch_features/score.py').read_text().replace('Path(__file__).resolve().parent',f"Path('{TP}')",1).replace("('④','⑬','①pc4','②s1')","('④','⑬','①pc4','②s1','⑯2経路')").replace('names[2:]','names[4:]').split('if len(names)==4:')[0]; exec(s_)
n='⑯2経路'
for b in ('②s1','①pc4'):
    for k,l,s,p in K: x=df(n,b,k); say(f'   {n}−{b} {l}: {x[0]*s:+.{p}f} [{x[1]*s:+.{p}f},{x[2]*s:+.{p}f}]')
x=[df(n,'②s1',k) for k in ('c_L_empty','c_R_empty','c2')]; say(f'比較: A（空振りで開く割合が②より高い、左右とも） {x[0][1]>0 and x[1][1]>0} / B（c2 が②より低い） {x[2][2]<0}')
(TP/'out/score.txt').write_text('\n'.join(out)+'\n'); print('\n'.join(out))
