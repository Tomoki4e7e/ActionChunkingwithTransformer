"""追加の記録 -> out/extra.txt（合否には使わない）"""
from pathlib import Path
src=(Path(__file__).resolve().parent.parent/'why_touch_unused/q3.py').read_text().replace('from base import *','from models import *').replace('WY/','TP/').replace('q3.txt','extra.txt').replace('m=Mod(n)','m=Mod2(n)'); exec(src)
M=pd.read_csv(TP/'out/meta.csv',keep_default_na=False)
for n in CK:
    for h,w in (('L',7),('R',16)): p=np.load(TP/f'out/pred_{n}.npz')['p'][((M.k=='c')&(M.dom==h)&(M.d=='empty')).to_numpy()]; g=p[:,:,w]; o=(g[:,:20]>.035).any(1); re=np.array([(a[j:]<.025).any() for a,j in zip(g,(g>.035).argmax(1))]); out.append(f'{n} 空振り {h}: 開く計画 {o.sum()}/{len(o)}、うち同じ計画で再び閉じる {100*re[o].mean() if o.any() else 0:.0f}%')
(TP/'out/extra.txt').write_text('\n'.join(out)+'\n'); print('\n'.join(out[-10:]))
