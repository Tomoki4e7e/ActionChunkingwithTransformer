"""2,3 の集計 -> out/an2.txt"""
from pathlib import Path
exec(Path(__file__).with_name('order.py').read_text().split("for k in ('実機'")[0])
cc=lambda v:np.corrcoef(v[:,0],v[:,1])[0,1]
def bs(v,f=cc): m=[f(v[rng.integers(0,len(v),len(v))]) for _ in range(2000)]; return f'{f(v):+.2f} [{np.percentile(m,2.5):+.2f},{np.percentile(m,97.5):+.2f}]'
for k in ('実機','学習用教示','未使用教示'):
    D=pd.read_csv(LC/f'out/sim_{k}.csv'); W=D.pivot(index='r',columns='c',values='D'); R=D.pivot(index='r',columns='c',values='R').add_prefix('R_'); W=W.join(R).join(D.drop_duplicates('r').set_index('r')[['Dreal','donor']]); W['pos']=W.index.map(pos); Dr=W.Dreal; W['Ddon']=W.donor.map(W.Dreal); c=['記録','直後で固定','基準','別試行の直後']
    Z=W.copy()
    for q in c+['R_'+q for q in c]+['Dreal','Ddon']: Z[q]=W[q]-W.groupby('pos')[q].transform('mean')
    say(f'■ 模擬 {k} n{len(W)} 実際のDのSD {Z.Dreal.std():.1f}')
    for q in c: say(f'  {q}: D平均 {W[q].mean():+.1f} SD {Z[q].std():.1f} | 実際のDとの相関 {bs(Z[[q,"Dreal"]].to_numpy())} | 模擬のDと右の計画の相関 {bs(Z[[q,"R_"+q]].to_numpy())}'+(f' | 触覚を借りた試行の実際のDとの相関 {bs(Z[[q,"Ddon"]].dropna().to_numpy())}' if q[0]=='別' else ''))
say('■ 触覚の成分（計画の動きの二乗平均の平方根 mm、括弧は「すべて」を替えたときの動きとの相関）')
for k in ('実機','学習用教示','未使用教示'):
    p=LC/f'out/parts_{k}.csv'
    if not p.exists(): continue
    X=pd.read_csv(p)
    for w,g in X.groupby('w'):
        a=g.pivot_table(index=['r','d'],columns='m',values=['dl','dr']); say(f'  {k} {w}: '+' / '.join(f'{m} 左{np.sqrt((a["dl"][m]**2).mean()):.1f}({a["dl"][m].corr(a["dl"]["すべて"]):+.2f}) 右{np.sqrt((a["dr"][m]**2).mean()):.1f}({a["dr"][m].corr(a["dr"]["すべて"]):+.2f})' for m in ('すべて','基準値','強さだけ','型だけ','せん断だけ','法線だけ')))
(LC/'out/an2.txt').write_text('\n'.join(out)+'\n')
