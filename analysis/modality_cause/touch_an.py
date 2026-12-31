"""後から（左の触覚が最大と分かった後）: 左の触覚は何を表しているか -> out/touch_an.txt"""
from pathlib import Path
exec(Path(__file__).with_name('tab.py').read_text())
F['pat']=F.sess.astype(str)
T=pd.concat([F.assign(dom='実機'),DD.assign(dom=np.where(DD.sp=='train','学習用教示','未使用教示'))]).set_index('run')
D=pd.read_csv(MG/'out/decomp.csv.gz'); D=D[D.l.isin((10,20,30))].groupby(['r','d','m']).v.mean().unstack('m'); r,d=[D.index.get_level_values(i) for i in (0,1)]
X=pd.DataFrame({k:T.loc[d,k].to_numpy(float)-T.loc[r,k].to_numpy(float) for k in ('left','cuff','hand')},index=D.index); X['touch']=D['左の触覚']; X['dom']=T.loc[r,'dom'].to_numpy(); X['r'],X['d']=r,d; X['same']=[a==b for a,b in zip(T.pat.reindex(r),T.pat.reindex(d))]
def reg(g,y,cs):
    A=g[cs].to_numpy(float); Y=g[y].to_numpy(float); rs=sorted(set(g.r)|set(g.d)); a,b=pd.Index(rs).get_indexer(g.r),pd.Index(rs).get_indexer(g.d); n=len(rs)
    f=lambda w:np.linalg.solve((A*w[:,None]).T@A,(A*w[:,None]).T@Y); m=np.array([f((k[a]*k[b]).astype(float)) for k in (np.bincount(rng.integers(0,n,n),minlength=n) for _ in range(2000))]); c=f(np.ones(len(A))); q=np.percentile(m,[2.5,97.5],axis=0); R2=1-((Y-A@c)**2).sum()/(Y**2).sum()
    return ' '.join(f'{k} {v:+.2f} [{q[0,i]:+.2f},{q[1,i]:+.2f}]' for i,(k,v) in enumerate(zip(cs,c)))+f' R2 {R2:.2f} 組{len(g)} 試行{n}'
for k,g in X.groupby('dom'):
    say(f'{k}\n  触覚による計画の動き ~ 左手+開口: {reg(g,"touch",["left","cuff"])}\n  触覚による計画の動き ~ 実際の右手の差: {reg(g,"touch",["hand"])}\n  触覚による計画の動き ~ 左手+開口+実際の右手: {reg(g,"touch",["left","cuff","hand"])}')
    if k=='実機': say('  同じ日の組だけ: '+reg(g[g.same],'touch',['left','cuff'])+'\n  違う日の組だけ: '+reg(g[~g.same],'touch',['left','cuff']))
say('実機の日ごとの本数 '+str(F.groupby('sess').size().to_dict()))
(MG/'out/touch_an.txt').write_text('\n'.join(out)+'\n')
