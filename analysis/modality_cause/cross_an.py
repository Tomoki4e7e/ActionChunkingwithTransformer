"""段階2の集計: 入れ替え後の計画が、受け手の左手・開口にどう合うか -> out/cross.txt"""
from pathlib import Path
exec(Path(__file__).with_name('tab.py').read_text())
T=pd.concat([F.assign(dom='実機'),DD.assign(dom=np.where(DD.sp=='train','学習用教示','未使用教示'))]).set_index('run')
def co(g,nb=1000):   # g: r x 列（元, 対照, 入れ替え）
    e=g.join(T[['pos','left','cuff']]); p=e.pos.astype('category').cat.codes.to_numpy(); V=e.drop(columns='pos').to_numpy(float); k=V.shape[1]; q=p.max()+1
    def f(i):
        v=V[i];c=p[i];n=np.bincount(c,minlength=q).clip(1); v=v-np.stack([np.bincount(c,v[:,j],minlength=q)/n for j in range(k)],1)[c]; return np.linalg.lstsq(v[:,-2:],v[:,:-2],rcond=None)[0]
    return f(np.arange(len(V))),np.array([f(rng.integers(0,len(V),len(V))) for _ in range(nb)])
s=lambda b,m:f'{b:+.2f} [{np.percentile(m,2.5):+.2f},{np.percentile(m,97.5):+.2f}]'
for w,don,ct in (('実機','学習用教示','実機'),('学習用教示','実機','学習用教示'),('未使用教示','実機','未使用教示')):
    D=pd.read_csv(MG/f'out/cross_{w}.csv'); b0=D[D.m=='元'].groupby('r').x.mean(); P=D[D.m!='元'].groupby(['ddom','m','r']).x.mean(); ms=list(dict.fromkeys(D.m[D.m!='元']))
    G=pd.DataFrame({'元':b0,**{f'{k}|{m}':P[k,m] for k in (don,ct) for m in ms}}); b,mm=co(G); c=list(G); say(f'■ 受け手 {w} n{len(G)}（元: 左手 {s(b[0,0],mm[:,0,0])} 開口 {s(b[1,0],mm[:,1,0])}）')
    for m in ms:
        i,j=c.index(f'{don}|{m}'),c.index(f'{ct}|{m}'); say(f'  {m} <- {don}: 左手 {b[0,i]:+.2f}（対照 {b[0,j]:+.2f}、差 {s(b[0,i]-b[0,j],mm[:,0,i]-mm[:,0,j])}） 開口 {b[1,i]:+.2f}（対照 {b[1,j]:+.2f}、差 {s(b[1,i]-b[1,j],mm[:,1,i]-mm[:,1,j])}） 高さの平均の変化 {(G.iloc[:,i]-b0).mean():+.1f}（対照 {(G.iloc[:,j]-b0).mean():+.1f}）mm')
(MG/'out/cross.txt').write_text('\n'.join(out)+'\n')
