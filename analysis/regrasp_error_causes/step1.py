"""手順1: 1回目・2回目・3回目以降の閉じ位置のずれ（右手）-> out/step1.txt, out/errors.csv"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,pandas as pd
ME=Path(__file__).resolve().parent; R=ME.parents[1]; rng=np.random.default_rng(0); out=[]
def say(*a): s=' '.join(map(str,a)); print(s); out.append(s)
A=pd.concat([pd.read_csv(R/'analysis/real_1224/regrasp/attempts.csv'),pd.read_csv(ME/'out/attempts_1229.csv')]); A=A[A.side=='R'].rename(columns=dict(px_='x',py_='y',pz_='z'))
A['src']=A.src.astype(str); D=A[A.src.str.startswith('demo')]; X=A[A.run.str.contains('_m4')&~A.src.str.startswith('demo')].copy()
SK=['12.5cm_10','trial_10cm_07','trial_5cm_07']; bad=X.run.map(lambda r:'m4r2_trial' in r and any(r.endswith(k) for k in SK))
X['ok']=(X.label=='grasp')&~bad; X['miss']=X.label.isin(['empty','none']); X['sess']=np.where(X.src=='1229','12-29',np.where(X.run.str.contains('trial'),'12-24',np.where(X.run.str.contains('avg'),'12-24夜','12-23')))
say('試行数',X.groupby('sess').run.nunique().to_dict()); f=X[X.n==1]; say('最初の右手の閉じ（位置×結果）\n',f.groupby(['sess','pos','label']).size().unstack(fill_value=0))
say('教示: 右手の最初の閉じの把持数',D[(D.n==1)&(D.label=='grasp')].groupby(['src','pos']).size().unstack().to_dict('index'))
V=['x','y','z']; def_=['ax','ay','az']
G=f[f.ok].groupby('pos')[V+def_+['hx','hy']].median(); nG=f[f.ok].groupby('pos').size(); dG=D[(D.n==1)&(D.label=='grasp')].groupby('pos')[V+def_+['hx','hy']].median()
say('目標（把持できた最初の閉じの中央値）件数',nG.to_dict()); say((G[V]).round(1).to_string()); say('教示の中央値'); say(dG[V].round(1).to_string()); say('教示の散らばりSD'); say(D[(D.n==1)&(D.label=='grasp')].groupby('pos')[V].std().round(1).to_string())
for nm,T in (('r',G),('d',dG)):
    for v in V: X[nm+v]=X[v]-X.pos.map(T[v])
    c=sum(X[a]*X.pos.map(T[a]) for a in def_)/np.sqrt(sum(X.pos.map(T[a])**2 for a in def_)); X[nm+'ang']=np.rad2deg(np.arccos(np.clip(c,-1,1))); X[nm+'3']=np.sqrt(sum(X[nm+v]**2 for v in V))
# 履き口基準: 手の画像位置 - 履き口の右端
X['oh']=X.hy-X.oyr; X['ol']=X.hx-X.oxr; H=X[(X.n==1)&X.ok].groupby('pos')[['oh','ol']].median(); X['roh']=X.oh-X.pos.map(H.oh); X['rol']=X.ol-X.pos.map(H.ol)
X['prevmiss']=X.groupby('run').miss.shift(1).fillna(False).infer_objects(copy=False).astype(bool); X.to_csv(ME/'out/errors.csv',index=False,float_format='%.5g')
def boot(d,c,n=2000,fn=np.mean):
    r=d.groupby('run')[c].mean().dropna().to_numpy(); 
    if len(r)<3: return f'{r.mean() if len(r) else np.nan:+6.1f} (試行{len(r)})'
    b=[fn(rng.choice(r,len(r))) for _ in range(n)]; return f'{fn(r):+6.1f} [{np.percentile(b,2.5):+.1f},{np.percentile(b,97.5):+.1f}]'
gr=[('1回目 把持',(X.n==1)&X.ok),('1回目 空振り',(X.n==1)&X.miss),('2回目 空振り',(X.n==2)&X.prevmiss&X.miss),('3回目以降 空振り',(X.n>2)&X.prevmiss&X.miss),('2回目以降 把持',(X.n>1)&X.prevmiss&X.ok)]
for nm,l in (('r','目標=実機の成功'),('d','目標=教示の成功')):
    say(f'\n== {l}')
    for g,m in gr:
        d=X[m&X[nm+'x'].notna()]; say(f'{g:12s} 閉じ{len(d):3d} 試行{d.run.nunique():2d} | '+' | '.join(f'{v} {boot(d,nm+v)}' for v in V+['3','ang']))
say('\n== 履き口の右端に対する手の画像上の位置（把持できた最初の閉じとの差, px）')
for g,m in gr: d=X[m]; say(f'{g:12s} 縦 {boot(d,"roh")} | 横 {boot(d,"rol")} | 履き口検出 {d.oyr.notna().mean():.2f}')
say('\n== 同じ試行の中: 2回目以降の空振り - 1回目の空振り（mm）')
q=[]
for r,g in X.groupby('run'):
    g=g.sort_values('n'); a=g.iloc[0]
    if not a.miss or a.n!=1: continue
    for k,s in (('2',g[(g.n==2)&g.miss]),('3+',g[(g.n>2)&g.miss])):
        if len(s): q.append(dict(run=r,pos=a.pos,k=k,**{v:s[v].mean()-a[v] for v in V},**{'a'+v:a['d'+v] for v in V},**{'b'+v:s['d'+v].mean() for v in V},d3=np.sqrt(sum(s['d'+v].mean()**2 for v in V))-a.d3,mv=np.linalg.norm([s[v].mean()-a[v] for v in V])))
Q=pd.DataFrame(q)
for k,d in Q.groupby('k'):
    say(f'{k}回目 試行{len(d)}: '+' | '.join(f'{v} {boot(d,v)}' for v in V)+f' | 目標（教示）からの距離の変化 {boot(d,"d3")} | 1回目からの移動 {boot(d,"mv")}')
    # 靴下位置を除いた相関
    e=d.copy(); 
    for v in V:
        for c in 'ab': e[c+v]-=e.groupby('pos')[c+v].transform('mean')
    def cr(e,v): return np.corrcoef(e['a'+v],e['b'+v])[0,1]
    say('   1回目とのずれの相関（位置の中 / 全体）: '+' '.join(f'{v} {cr(e,v):.2f} / {cr(d,v):.2f} [{np.nanpercentile([cr(d.iloc[rng.integers(0,len(d),len(d))],v) for _ in range(1000)],[2.5,97.5]).round(2)}]' for v in V))
say('\n== 位置ごと（教示の中央値との差, 空振り, 試行平均）'); 
for p in sorted(X.pos.unique()):
    say(p,'cm: '+' || '.join(f'{g} n{X[m&(X.pos==p)].run.nunique()} '+' '.join(f'{v}{X[m&(X.pos==p)].groupby("run")["d"+v].mean().mean():+.0f}' for v in V) for g,m in gr))
(ME/'out/step1.txt').write_text('\n'.join(out)+'\n')
