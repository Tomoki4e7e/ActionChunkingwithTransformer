"""寄与の分解の集計 -> out/decomp.txt"""
from pathlib import Path
exec(Path(__file__).with_name('tab.py').read_text())
T=pd.concat([F.assign(dom='実機'),DD.assign(dom=np.where(DD.sp=='train','学習用教示','未使用教示'))]).set_index('run')
D=pd.read_csv(MG/'out/decomp.csv.gz').groupby(['r','d','l','m']).v.mean().reset_index(); D['dom']=D.r.map(T.dom)
for k in ('left','cuff'): D['d'+k]=D.d.map(T[k])-D.r.map(T[k])
M=['左腕の関節','左の触覚','左のトルク','画像:左手側','画像:開口','画像:右手側','画像:背景','右腕の関節','右の触覚','右のトルク','グリッパ幅など']; NB=2000
def fit(g):
    W=g.pivot_table(index=['r','d','l'],columns='m',values='v')[M]; X=g.drop_duplicates(['r','d','l']).set_index(['r','d','l']).loc[W.index][['dleft','dcuff']].to_numpy(); Y=np.c_[W.to_numpy(),W.sum(axis=1)]
    rs=sorted(set(g.r)|set(g.d)); ix={r:i for i,r in enumerate(rs)}; a=np.array([ix[i[0]] for i in W.index]); b=np.array([ix[i[1]] for i in W.index]); n=len(rs)
    XX=np.einsum('ij,ik->ijk',X,X).reshape(len(X),4); XY=np.einsum('ij,ik->ijk',X,Y).reshape(len(X),-1)
    # 与え手と受け手の両方を再抽出
    f=lambda w: np.linalg.solve((w@XX).reshape(2,2),(w@XY).reshape(2,-1))
    c=[np.bincount(rng.integers(0,n,n),minlength=n) for _ in range(NB)]; return f(np.ones(len(X))),np.array([f((k[a]*k[b]).astype(float)) for k in c]),len(set(g.r)),Y.std(0)
s=lambda b,m:f'{b:+.2f} [{np.percentile(m,2.5):+.2f},{np.percentile(m,97.5):+.2f}]'
for t,ls in (('30・20・10前',(10,20,30)),('45前',(45,)),('5前',(5,))):
    R_={k:fit(g) for k,g in D[D.l.isin(ls)].groupby('dom')}; say(f'■ {t}  試行 '+str({k:v[2] for k,v in R_.items()}))
    for j,n in enumerate(('左手の高さに対する係数','開口の高さに対する係数')):
        say(f' {n}')
        for i,m in enumerate(M+['合計']):
            a,b,c=(R_[k] for k in ('学習用教示','未使用教示','実機')); say(f'  {m}: 学習用 {s(a[0][j,i],a[1][:,j,i])} 未使用 {s(b[0][j,i],b[1][:,j,i])} 実機 {s(c[0][j,i],c[1][:,j,i])} | 学習用-実機 {s(a[0][j,i]-c[0][j,i],a[1][:,j,i]-c[1][:,j,i])}')
    say(' 入れ替えによる計画の動きの大きさ SD mm: '+' '.join(f'{m} '+'/'.join(f'{R_[k][3][i]:.0f}' for k in ('学習用教示','未使用教示','実機')) for i,m in enumerate(M+['合計'])))
O=pd.read_csv(MG/'out/orig.csv'); O=O.join(T[['pos','left','cuff','dom','hand']],on='r'); say('■ 時刻別の係数（計画 / 右手の現在位置）左手, 開口')
for k,g in O.groupby('dom'):
    for y in ('plan','now'):
        o=[]
        for l,e in g.groupby('l'):
            e=e.copy(); 
            for c in ('left','cuff',y): e[c]-=e.groupby('pos')[c].transform('mean')
            b=np.linalg.lstsq(e[['left','cuff']],e[y],rcond=None)[0]; o.append(f'{l}前 {b[0]:+.2f},{b[1]:+.2f}')
        say(f'  {k} {y}: '+' | '.join(o))
(MG/'out/decomp.txt').write_text('\n'.join(out)+'\n')
