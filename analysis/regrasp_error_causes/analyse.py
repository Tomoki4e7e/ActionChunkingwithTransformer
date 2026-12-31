"""候補A〜Hの集計 -> out/analyse.txt"""
import sys; from pathlib import Path; import numpy as np,pandas as pd
ME=Path(__file__).resolve().parent; rng=np.random.default_rng(0); out=[]
def say(*a): s=' '.join(map(str,a)); print(s); out.append(s)
D=pd.read_csv(ME/'out/swap.csv'); Q=pd.read_csv(ME/'out/cycles.csv')
def ci(v): return f'[{np.nanpercentile(v,2.5):+.2f},{np.nanpercentile(v,97.5):+.2f}]'
def bm(d,c,n=2000):
    r=d.groupby('run')[c].mean().dropna().to_numpy(); return f'{r.mean():+.1f} [{np.percentile([rng.choice(r,len(r)).mean() for _ in range(n)],2.5):+.1f},{np.percentile([rng.choice(r,len(r)).mean() for _ in range(n)],97.5):+.1f}] n{len(r)}' if len(r)>2 else f'{r.mean():+.1f} n{len(r)}'
K=['run','kind','n','lead']; b=D[D.donor=='-'].set_index(K)[['x','y','z','j']]; D=D[D.donor!='-'].join(b,on=K,rsuffix='0')
for v in 'xyz': D['d'+v]=D[v]-D[v+'0']
tg=Q[(Q.n==1)&Q.ok].groupby('pos').hx.median(); D['want']=D.dpos.map(tg)-D.pos.map(tg)
order=['画像','右腕の関節','左腕の関節','指の開き','トルク','右の触覚','左の触覚','画像以外すべて','すべて']
say('== A1 別の靴下位置（5cm以上違う）の入力に替えたときの、計画の閉じる位置の追従（脚方向。傾き = 計画の移動/本来の移動。試行ブートストラップ）')
def slope(d): return (d.dx*d.want).sum()/(d.want**2).sum()
for k,d in D[D.donor=='other'].groupby('kind'):
    for w in order:
        e=d[d.what==w]; g=[x for _,x in e.groupby('run')]; A=np.array([(x.dx*x.want).sum() for x in g]); B=np.array([(x.want**2).sum() for x in g]); I=rng.integers(0,len(g),(2000,len(g))); say(f'  {k} {w:8s} 傾き {A.sum()/B.sum():+.2f} {ci(A[I].sum(1)/B[I].sum(1))} 試行{len(g)}')
say('\n== A2 空振り後の場面に、同じ試行の最初の接近の値を入れたときの、計画の閉じる位置の変化（mm, x=脚の上）')
o=D[D.donor=='own']
for nm,e0 in (('全部の閉じ直し',o),('空振りした閉じ直し',o[~o.ok]),('3回目以降',o[o.n>2])):
    say(' ',nm); 
    for w in order: e=e0[e0.what==w]; say(f'    {w:8s} x {bm(e,"dx")} | y {bm(e,"dy")} | z {bm(e,"dz")}')
f=Q[Q.n==1].set_index('run'); re=Q[(Q.n>1)&Q.prevmiss].copy(); mi=re[re.miss]; fg,fm=Q[(Q.n==1)&Q.ok],Q[(Q.n==1)&Q.miss]
say(f'\n== C 閉じる直前（3〜6ステップ前）の最新計画が示す閉じる位置 - 実際に閉じた位置')
for nm,d in (('1回目 把持',fg),('1回目 空振り',fm),('閉じ直し 空振り',mi),('閉じ直し 把持',re[re.ok])):
    d=d.copy(); 
    for v in 'xyz': d['c'+v]=d['pc'+v]-d['h'+v]
    d['pex']=d.ex+d.cx; say(f'  {nm}: x {bm(d,"cx")} y {bm(d,"cy")} z {bm(d,"cz")} | 計画の閉じ位置の目標との差 x {bm(d,"pex")} | 閉じるまで {bm(d,"pj")} ステップ')
say('  開いている時間（ステップ） 中央値 %.0f [10-90%% %.0f-%.0f]'%(re.topen.median(),re.topen.quantile(.1),re.topen.quantile(.9)))
say('\n== F 指令 - 次のステップの実測（mm）と速度')
for nm,d in (('1回目 把持',fg),('1回目 空振り',fm),('閉じ直し 空振り',mi),('閉じ直し 把持',re[re.ok])): say(f'  {nm}: x {bm(d,"trx")} y {bm(d,"try")} z {bm(d,"trz")} | 速度 mm/ステップ {bm(d,"speed")}')
say('\n== B 周期の中の動き（空振りの閉じ→開く→次の閉じ, mm）')
for nm,d in (('全部',re),('次も空振り',mi),('次は把持',re[re.ok]),('2回目だけ',re[re.n==2])): say(f'  {nm}: 閉じている間の上昇 x {bm(d,"openx")} y {bm(d,"openy")} | 開いてから閉じるまで x {bm(d,"back")}（最も下 {bm(d,"minx")}） | 脚から離れる量 {bm(d,"away")} | 最大の離れ {bm(d,"path")}')
say(f'  1回目の接近（40ステップ前から）: 脚から離れた所から {bm(Q[Q.n==1],"away")}')
def within(d,a,b,by):
    e=d[[a,b]+by].dropna(); e=e[e.groupby(by)[a].transform('size')>1]; x=e[a]-e.groupby(by)[a].transform('mean'); y=e[b]-e.groupby(by)[b].transform('mean'); return np.corrcoef(x,y)[0,1],len(e)
def cb(d,a,b,by=['pos'],n=1000):
    g=[x for _,x in d.groupby('run')]; v=within(d,a,b,by); s=[]
    for _ in range(n):
        try: s.append(within(pd.concat([g[i] for i in rng.integers(0,len(g),len(g))]),a,b,by)[0])
        except Exception: pass
    return f'{v[0]:+.2f} {ci(s)} n{v[1]}'
re['startx']=re.hx-re.back-re.pos.map(tg); re['prevex']=re.ex-re.back-re.openx
say('  次の閉じのずれ ex との相関（靴下位置の中）: 開いた時の高さ',cb(re,'startx','ex'),'| 戻り量',cb(re,'back','ex'),'| 脚から離れた量',cb(re,'away','ex'),'| 開いている時間',cb(re,'topen','ex'),'| 前の閉じのずれ',cb(re,'prevex','ex'))
X=re[['startx','ex','run','pos']].dropna(); X=X.assign(a=X.startx-X.groupby('run').startx.transform('mean'),b=X.ex-X.groupby('run').ex.transform('mean')); say(f'  試行の中での傾き ex/開いた時の高さ {(X.a*X.b).sum()/(X.a**2).sum():.2f}')
say('\n== D 履き口の移動（1回目の空振りの直前 → 閉じ直しの直前, px）')
r=re.join(f[['oxl','oyl','oxr','oyr','ow','otilt','hx']],on='run',rsuffix='_1')
for c in ('oxr','oyr','oxl','oyl','ow','otilt'): r['d'+c]=r[c]-r[c+'_1']
r['moved']=np.hypot(r.doxr,r.doyr); r['dh']=r.hx-r.hx_1
for nm,d in (('2回目',r[r.n==2]),('3回目以降',r[r.n>2]),('次も空振り',r[r.miss]),('次は把持',r[r.ok])): say(f'  {nm}: 右端 横 {bm(d,"doxr")} 縦 {bm(d,"doyr")} | 左端 縦 {bm(d,"doyl")} | 幅 {bm(d,"dow")} | 傾き {bm(d,"dotilt")} | 移動の大きさ {bm(d,"moved")}')
# 縦px→mm: 靴下位置ごとの中央値から
m=Q[Q.n==1].groupby('pos')[['oyr','hx']].median(); sc=np.polyfit(m.oyr,m.hx,1)[0]; say(f'  縦 1px あたり {sc:.1f} mm（5位置の、履き口の縦位置と手の高さから）')
r['dopen_mm']=r.doyr*sc; r['resid']=r.dh-r.dopen_mm
for nm,d in (('2回目',r[r.n==2]),('3回目以降',r[r.n>2])): say(f'  {nm}: 手の移動 x {bm(d,"dh")}、履き口の移動 {bm(d,"dopen_mm")} mm → 残り {bm(d,"resid")}')
say('  手の移動と履き口の移動の相関（位置の中）',cb(r,'dopen_mm','dh'))
say('\n== E 履き口が検出できない割合 1回目 %.3f 閉じ直し %.3f; 幅と ex の相関 %s; 幅と空振り: '%(Q[Q.n==1].oyr.isna().mean(),re.oyr.isna().mean(),cb(re,'ow','ex')),bm(re[re.ok],'ow'),'vs',bm(mi,'ow'))
say('\n== G 左手（閉じ直し時点）と右手のずれ ex の相関（靴下位置の中）')
Q1=Q[Q.n==1]
for c,l in (('Lx','左手の高さ'),('Ly','左手の左右'),('Lt','左の触覚'),('Ltq','左腕トルク'),('dLx','左手の移動')):
    say(f'  {l}: 1回目 {cb(Q1,c,"ex") if c!="dLx" else "-"} | 閉じ直し {cb(re,c,"ex")}')
say('  1回目 空振り/把持の左手の高さの差（位置の中）', '; '.join(f'{p}cm {fm[fm.pos==p].Lx.mean()-fg[fg.pos==p].Lx.mean():+.0f}' for p in (5,7.5,10,12.5)))
say('\n== H 閉じる3〜6ステップ前の右の触覚（基準との差）とトルク: 1回目',bm(Q1,'Rt'),'/',bm(Q1,'Rtq'),' 閉じ直し',bm(re,'Rt'),'/',bm(re,'Rtq'))
(ME/'out/analyse.txt').write_text('\n'.join(out)+'\n')
