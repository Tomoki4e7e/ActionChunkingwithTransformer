"""後から: 教示の日の違いの影響と、基準値/接触分の集計 -> out/day_an.txt"""
from pathlib import Path
exec(Path(__file__).with_name('tab.py').read_text())
T=pd.concat([F.assign(dom='実機'),DD.assign(dom=np.where(DD.sp=='train','学習用教示','未使用教示'))]).set_index('run'); T['day']=[r[:10] if T.dom[r]!='実機' else str(T.sess[r]) for r in T.index]; T['mid']=T[['aimx30','aimx20','aimx10']].mean(axis=1); T['g']=T.pos.astype(str)+T.day
sh=lambda b,m:f'{b:+.2f} [{np.percentile(m,2.5):+.2f},{np.percentile(m,97.5):+.2f}]'
def co(e,y,by,nb=1000):
    e=e.dropna(subset=[y]); e=e[e.groupby(by)[y].transform('size')>1]; p=e[by].astype('category').cat.codes.to_numpy(); V=e[['left','cuff',y]].to_numpy(float); q=p.max()+1
    def f(i): v=V[i];c=p[i];n=np.bincount(c,minlength=q).clip(1); v=v-np.stack([np.bincount(c,v[:,j],minlength=q)/n for j in range(3)],1)[c]; return np.linalg.lstsq(v[:,:2],v[:,2],rcond=None)[0]
    m=np.array([f(rng.integers(0,len(V),len(V))) for _ in range(nb)]); b=f(np.arange(len(V))); return f'左手 {sh(b[0],m[:,0])} 開口 {sh(b[1],m[:,1])} n{len(V)}'
say('■ 係数: 同じ位置の中 / 同じ位置かつ同じ日の中')
for k,e in (('学習用教示',T[T.dom=='学習用教示']),('教示すべて',T[T.dom!='実機']),('実機',T[T.dom=='実機'])):
    for y,l in (('hand','実際の右手'),('mid','④の計画')): say(f'  {k} {l}: {co(e,y,"pos")} / {co(e,y,"g")}')
say('教示の日×位置の本数と、右手・開口・左手の高さ（位置の平均との差 mm）')
e=T[T.dom!='実機'].copy()
for c in ('hand','cuff','left'): e[c]-=e.groupby('pos')[c].transform('mean')
say(e.groupby(['pos','day'])[['hand','cuff','left']].mean().round(0).assign(n=e.groupby(['pos','day']).size()).to_string())
p=MG/'out/base_swap.csv'
if p.exists():
    D=pd.read_csv(p).groupby(['r','d','m']).v.mean().reset_index(); D['dom']=D.r.map(T.dom)
    for c in ('left','cuff','hand'): D['d'+c]=D.d.map(T[c])-D.r.map(T[c])
    D['same']=D.r.map(T.day)==D.d.map(T.day); say('■ 左の触覚の入れ替え（計画の動き）: 大きさ、左手・開口への係数、相手の実際の右手への係数')
    def reg(g,cs):
        A=g[cs].to_numpy(float);Y=g.v.to_numpy(float);rs=sorted(set(g.r)|set(g.d));a,b=pd.Index(rs).get_indexer(g.r),pd.Index(rs).get_indexer(g.d);n=len(rs);f=lambda w:np.linalg.solve((A*w[:,None]).T@A,(A*w[:,None]).T@Y);m=np.array([f((c[a]*c[b]).astype(float)) for c in (np.bincount(rng.integers(0,n,n),minlength=n) for _ in range(1000))]);b_=f(np.ones(len(A)));return ' '.join(f'{c[1:]} {sh(b_[i],m[:,i])}' for i,c in enumerate(cs))
    for k in ('学習用教示','未使用教示','実機'):
        for n in ('触覚すべて','基準値だけ','接触分だけ'):
            g=D[(D.dom==k)&(D.m==n)]; say(f'  {k} {n}: SD {g.v.std():.1f}mm（同じ日 {g.v[g.same].std():.1f} 違う日 {g.v[~g.same].std():.1f}）| {reg(g,["dleft","dcuff"])} | {reg(g,["dhand"])} 組{len(g)}')
(MG/'out/day_an.txt').write_text('\n'.join(out)+'\n')
