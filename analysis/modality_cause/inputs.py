"""段階4,5と、左の触覚の中身 -> out/inputs.txt（fix, 触覚の中身は後から）"""
import os; os.environ['OMP_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='4'
from pathlib import Path
exec(Path(__file__).with_name('tab.py').read_text())
T=pd.concat([F.assign(dom='実機'),DD.assign(dom=np.where(DD.sp=='train','学習用教示','未使用教示'))]).set_index('run'); DM=('学習用教示','未使用教示','実機')
def wi(e,cs):
    e=e.copy()
    for c in cs: e[c]=e[c]-e.groupby('pos')[c].transform('mean')
    return e
def boot(e,cs,fn,nb=1000): 
    p=e.pos.astype('category').cat.codes.to_numpy(); V=e[cs].to_numpy(float); q=p.max()+1
    def f(i): v=V[i];c=p[i];n=np.bincount(c,minlength=q).clip(1); return fn(v-np.stack([np.bincount(c,v[:,j],minlength=q)/n for j in range(V.shape[1])],1)[c])
    return f(np.arange(len(V))),np.array([f(rng.integers(0,len(V),len(V))) for _ in range(nb)])
sh=lambda b,m:f'{b:+.2f} [{np.percentile(m,2.5):+.2f},{np.percentile(m,97.5):+.2f}]'
co=lambda v: np.linalg.lstsq(v[:,-2:],v[:,:-2],rcond=None)[0].T.ravel()
say('■ 入力を位置ごとに共通の値へ固定したときの計画（30・20・10前の平均）。基準からのずれ=同じ位置の中で、開口から決まる理想の高さとのずれのSD。教示は操縦者の右手とのずれのSDも')
X=pd.read_csv(MG/'out/fix.csv'); X=X.groupby(['r','m','l']).x.mean().groupby(['r','m']).mean().unstack('m'); ms=['元']+[c for c in X if c!='元']
for k in DM:
    e=X.join(T[['pos','left','cuff','hand','dom']]); e=e[e.dom==k]
    for m in ms:
        g=e.assign(y=e[m]-e.cuff,h=e[m]-e.hand,y0=e['元']-e.cuff,h0=e['元']-e.hand); b,mm=boot(g,[m,'left','cuff'],co); q,qq=boot(g,['y','h','y0','h0'],lambda v:np.r_[v.std(0),v[:,0].std()-v[:,2].std(),v[:,1].std()-v[:,3].std()]); say(f'  {k} {m}: 左手 {sh(b[0],mm[:,0])} 開口 {sh(b[1],mm[:,1])} | 基準からのずれ {q[0]:.1f}mm（元との差 {sh(q[4],qq[:,4])}）'+('' if k=='実機' else f' 操縦者とのずれ {q[1]:.1f}mm（差 {sh(q[5],qq[:,5])}）'))
say('■ 右腕だけを④の指令で進める模擬（教示の画像・左手のまま）左手, 開口')
O=pd.read_csv(MG/'out/orig.csv'); L=pd.read_csv(MG/'out/loop.csv')
for k in DM:
    e=L[L.l==1].set_index('r').join(T[['pos','left','cuff','dom']]); e=e[e.dom==k]; o=O[O.l==5].set_index('r').plan; e['o']=o.reindex(e.index); b,m=boot(e,['plan','o','left','cuff'],co); say(f'  {k} n{len(e)} 模擬の最後の計画: 左手 {sh(b[0],m[:,0])} 開口 {sh(b[1],m[:,1])} | 記録のまま（5前） 左手 {sh(b[2],m[:,2])} 開口 {sh(b[3],m[:,3])} | 差 左手 {sh(b[0]-b[2],m[:,0]-m[:,2])} 開口 {sh(b[1]-b[3],m[:,1]-m[:,3])}')
# 入力の読み込み（20前）
R=A_.parent; import csv
ST={}; P=R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'
for sp in ('train','test','eval'):
    s=np.load(P/sp/'robot_states.npy',mmap_mode='r')
    for i,x in enumerate(csv.DictReader((P/sp/'episodes.csv').open())):
        if x['episode'] in T.index: c=int(T.close[x['episode']]); ST[x['episode']]=np.stack([np.array(s[i,c-l]) for l in (10,20,30)])
for r in F.run: c=int(T.close[r]); ST[r]=pd.read_csv(R/'output/online'/r/'inference.csv',usecols=[f'observed_{i}' for i in range(216)],nrows=c+1)[[f'observed_{i}' for i in range(216)]].to_numpy()[[c-10,c-20,c-30]]
S=np.array([ST[r].mean(0) for r in T.index]); z=np.load(R/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/dataset_stats.npz'); Z=(S-z['qpos_mean'])/z['qpos_std']; dom=T.dom.to_numpy(); ps=T.pos.to_numpy(); tr=dom=='学習用教示'
MOD={'左腕の関節':range(7),'右腕の関節':range(9,16),'グリッパ幅など':[7,8,16,17],'左のトルク':range(18,27),'右のトルク':range(27,36),'右の触覚':range(36,126),'左の触覚':range(126,216)}
say('■ 学習用教示（同じ位置）で最も近い3本までの距離（標準化後の二乗平均、学習用どうしの中央値=1）')
org=O[O.l.isin((10,20,30))].groupby('r').plan.mean().reindex(T.index).to_numpy()
for m,ix in MOD.items():
    ix=list(ix); d=np.array([np.sort([np.sqrt(((Z[i,ix]-Z[j,ix])**2).mean()) for j in np.flatnonzero(tr&(ps==ps[i])) if j!=i])[:3].mean() for i in range(len(Z))]); d/=np.median(d[tr]); e=T.assign(d=d,ex=np.abs(org-T.cuff)); u=e[e.dom=='実機']; g=u.d-u.groupby('pos').d.transform('mean'); h=(org-T.cuff.to_numpy()-0)[dom=='実機']; h=pd.Series(h,index=u.index); h=(h-h.groupby(u.pos).transform('mean')).abs(); say(f'  {m}: 未使用 {np.median(d[dom=="未使用教示"]):.2f} 実機 {np.median(d[dom=="実機"]):.2f} | 実機で外れの大きさと計画のずれの大きさの相関 {np.corrcoef(g,h)[0,1]:+.2f}')
say('■ 左の触覚から読めるもの（位置の中、リッジ、決定係数。学習用と実機は1本抜き）')
W=Z[:,126:216].copy(); Y={'左手の高さ':T.left.to_numpy(float),'開口の高さ':T.cuff.to_numpy(float),'実際の右手の高さ':T.hand.to_numpy(float)}
def ctr(a,i): a=a.copy(); 
def cen(a,mask): 
    a=np.array(a,float)[mask]; p=ps[mask]
    for q in set(p): a[p==q]-=a[p==q].mean(0)
    return a
def rid(A,y,B,lam): K=A@A.T; return B@A.T@np.linalg.solve(K+lam*np.eye(len(A)),y)
for lam in (30,300):
    for n,y in Y.items():
        o=[]
        for k in DM:
            m=dom==k; A=cen(W,m); t=cen(y,m); H=A@A.T; H=H@np.linalg.inv(H+lam*np.eye(len(A))); p=t-(t-H@t)/(1-np.diag(H)); o.append(f'{k}の中 {1-((t-p)**2).sum()/(t**2).sum():+.2f}(相関{np.corrcoef(t,p)[0,1]:+.2f})')
        A=cen(W,tr); t=cen(y,tr)
        for k in DM[1:]: m=dom==k; p=rid(A,t,cen(W,m),lam); o.append(f'学習用→{k} 相関{np.corrcoef(p,cen(y,m))[0,1]:+.2f}')
        say(f'  罰則{lam} {n}: '+' | '.join(o))
A=cen(W,tr); 
for lam in (30,300): p=rid(A,cen(Y['実際の右手の高さ'],tr),cen(W,dom=='実機'),lam); say(f'  教示の「触覚→右手の高さ」を実機の触覚に当てた値と、実機の左手の高さの相関 {np.corrcoef(p,cen(Y["左手の高さ"],dom=="実機"))[0,1]:+.2f}（罰則{lam}）')
q=np.maximum(S[:,126:216]-0,0).sum(1); say('  触覚の合計と左手の高さの相関（位置の中） '+' '.join(f'{k} {np.corrcoef(cen(q,dom==k),cen(Y["左手の高さ"],dom==k))[0,1]:+.2f}' for k in DM))
say('■ 触覚による計画の動きが実際の右手の差をどれだけ当てるか（学習用 対 未使用）')
D=pd.read_csv(MG/'out/decomp.csv.gz'); D=D[D.l.isin((10,20,30))]; D['g']=np.where(D.m=='左の触覚','触覚','他'); G=D.groupby(['r','d','l','m','g']).v.mean().groupby(['r','d','l','g']).sum().groupby(['r','d','g']).mean().unstack('g').reset_index(); G['dh']=T.hand.reindex(G.d).to_numpy()-T.hand.reindex(G.r).to_numpy(); G['dom']=T.dom.reindex(G.r).to_numpy(); B={}
for k in DM[:2]:
    g=G[G.dom==k]; rs=sorted(set(g.r)|set(g.d)); a,b=pd.Index(rs).get_indexer(g.r),pd.Index(rs).get_indexer(g.d); n=len(rs); Q=g[['触覚','他']].to_numpy()*g[['dh']].to_numpy(); f=lambda w:(w@Q)/(w@(g.dh.to_numpy()**2)); B[k]=(f(np.ones(len(g))),np.array([f((c[a]*c[b]).astype(float)) for c in (np.bincount(rng.integers(0,n,n),minlength=n) for _ in range(2000))]))
for i,n in enumerate(('左の触覚','ほかの入力の合計')): a,b=B[DM[0]],B[DM[1]]; say(f'  {n}: 学習用 {sh(a[0][i],a[1][:,i])} 未使用 {sh(b[0][i],b[1][:,i])} 差 {sh(a[0][i]-b[0][i],a[1][:,i]-b[1][:,i])}')
(MG/'out/inputs.txt').write_text('\n'.join(out)+'\n')
