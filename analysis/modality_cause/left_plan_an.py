"""後から: 左手と右手の計画が触覚で一緒に動くか、左手はつかんだ後に動いているか -> out/left_plan2.txt"""
from pathlib import Path
exec(Path(__file__).with_name('tab.py').read_text())
D=pd.read_csv(MG/'out/left_plan.csv'); T=pd.concat([F.assign(dom='実機'),DD.assign(dom=np.where(DD.sp=='train','学習用教示','未使用教示'))]).set_index('run'); T['mv']=T.left-T.leftc; T['mid']=T[['aimx30','aimx20','aimx10']].mean(axis=1)
G=pd.read_csv(MG/'out/fix.csv'); G=G.groupby(['r','m']).x.mean().unstack('m'); T['te']=G['元']-G['左の触覚']
def bs(v,f):
    i=rng.integers(0,len(v),(2000,len(v))); m=[f(v[k]) for k in i]; return f'{f(v):+.2f} [{np.nanpercentile(m,2.5):+.2f},{np.nanpercentile(m,97.5):+.2f}]'
cc=lambda v:np.corrcoef(v[:,0],v[:,1])[0,1]
for k in ('学習用教示','未使用教示','実機'):
    g=D[D.dom==k]; rs=[x[['L','R']].to_numpy() for _,x in g.groupby('r')]; i=rng.integers(0,len(rs),(500,len(rs))); f=lambda ix:np.corrcoef(np.concatenate([rs[j] for j in ix]).T)[0,1]; m=[f(x) for x in i]
    e=T[T.dom==k].dropna(subset=['leftc']).copy(); 
    for c in ('left','leftc','mv','mid','te'): e[c]-=e.groupby('pos')[c].transform('mean')
    say(f'{k} n{len(e)}: 触覚を替えたときの左手と右手の計画の動きの相関 {f(range(len(rs))):+.2f} [{np.percentile(m,2.5):+.2f},{np.percentile(m,97.5):+.2f}]')
    say(f'   左手の位置のばらつきSD: つかんだ時 {e.leftc.std():.1f} つかんだ後の移動 {e.mv.std():.1f} 右が閉じる時 {e.left.std():.1f} mm / つかんだ後の移動の平均 {(T[T.dom==k].mv).mean():+.1f} mm')
    for c,n in (('leftc','つかんだ時の左手'),('mv','つかんだ後の左手の移動'),('left','右が閉じる時の左手')): say(f'   左の触覚による右手の計画の動き と {n} の相関 {bs(e[[c,"te"]].to_numpy(),cc)}')
(MG/'out/left_plan2.txt').write_text('\n'.join(out)+'\n')
