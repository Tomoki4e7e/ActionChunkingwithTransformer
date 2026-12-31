"""0と分解 -> out/analyse.txt"""
from pathlib import Path; import numpy as np,pandas as pd
ME=Path(__file__).resolve().parent; R=ME.parents[1]; rng=np.random.default_rng(0); out=[]
def say(*a): s=' '.join(map(str,a)); print(s); out.append(s)
F=pd.read_csv(ME/'out/first.csv'); D=pd.read_csv(ME/'out/demo.csv'); G=D[D.ok].dropna(subset=['oyr'])
def b(v,n=4000):
    v=np.asarray(v,float); v=v[np.isfinite(v)]
    if len(v)<3: return f'{v.mean() if len(v) else np.nan:+.1f} n{len(v)}'
    m=rng.choice(v,(n,len(v))).mean(1); return f'{v.mean():+.1f} [{np.percentile(m,2.5):+.1f},{np.percentile(m,97.5):+.1f}] n{len(v)}'
def diff(d,c,by='pos'):   # 位置の中の 空振り-把持（固定効果）
    d=d[d.ok|d.miss].dropna(subset=[c]); 
    def f(e):
        P=pd.get_dummies(e[by]).to_numpy(float); P=P[:,P.sum(0)>0]; return np.linalg.lstsq(np.c_[e.miss.astype(float),P],e[c],rcond=None)[0][0]
    m=[]
    for _ in range(600):
        e=d.iloc[rng.integers(0,len(d),len(d))]
        if e.miss.nunique()==2: m.append(f(e))
    return f'{f(d):+.1f} [{np.percentile(m,2.5):+.1f},{np.percentile(m,97.5):+.1f}]'
p=np.polyfit(G.oyr,G.hand,1); say(f'理想の高さ（教示の把持 n{len(G)}）= {p[0]:.2f} x 履き口 + {p[1]:.0f}, 残差SD {(G.hand-np.polyval(p,G.oyr)).std():.1f} mm; 学習だけで当てはめた傾き {np.polyfit(G.oyr[G.sp=="train"],G.hand[G.sp=="train"],1)[0]:.2f}')
F['ideal']=np.polyval(p,F.oyr); D['ideal']=np.polyval(p,D.oyr); m=G.groupby('pos').hand.median(); F['e_pos']=F.hand-F.pos.map(m); F['e_cuff']=F.hand-F.ideal; tr=F[F.ok].groupby('pos').hand.median(); F['e_rob']=F.hand-F.pos.map(tr)
F['e_img']=-(F.oyr)*0
say('\n== 0 基準ごとの1回目のずれ（mm）')
for c,l in (('e_rob','実機の成功の中央値（前回）'),('e_pos','教示の成功の中央値'),('e_cuff','教示の履き口→高さ')):
    say(f'  {l}: 空振り {b(F[F.miss][c])} | 把持 {b(F[F.ok][c])} | 位置の中の差 {diff(F,c)}')
say(f'  位置と日の中の差（履き口基準）',diff(F.assign(k=F.pos.astype(str)+F.sess),'e_cuff','k'),'| 12.5cmを除く',diff(F[F.pos!=12.5],'e_cuff'),'前回の基準で12.5cmを除く空振り',b(F[F.miss&(F.pos!=12.5)].e_rob))
say(f'  空振りのうち、理想より上 {(F[F.miss].e_cuff>0).sum()}/{F[F.miss].e_cuff.notna().sum()}, 把持 {(F[F.ok].e_cuff>0).sum()}/{F[F.ok].e_cuff.notna().sum()}; 把持の中央値より上の空振り {(F[F.miss].e_cuff>F[F.ok].e_cuff.median()).sum()}')
say('  位置別（履き口基準）');
for (q,s),g in F.groupby(['pos','sess']): say(f'    {q}cm {s}: 空振り {b(g[g.miss].e_cuff)}（前回基準 {b(g[g.miss].e_rob)}） | 把持 {b(g[g.ok].e_cuff)} | 履き口 {g.oyr.median():.0f}px 教示 {G[G.pos==q].oyr.median():.0f}px')
A=pd.read_csv(R/'analysis/real_1224/regrasp/attempts.csv',low_memory=False); A=A[(A.side=='R')&(A.n==1)&(A.src.astype(str)=='old')&~A.run.str.contains('_m4')].copy(); A['ok']=A.label=='grasp'; A['miss']=A.label.isin(['empty','none']); A['hand']=A.px_; A['e_cuff']=A.hand-np.polyval(p,A.oyr); A['mod']=A.run.str.replace(r'_(normal|m\d).*|_[0-9.]+cm.*','',regex=True)
say(f'\n  他のモデル（12-15以降, n{len(A)}）: 空振り {b(A[A.miss].e_cuff)} | 把持 {b(A[A.ok].e_cuff)} | 位置の中の差 {diff(A,"e_cuff")}')
for k,g in A.groupby('mod'):
    if g.miss.sum()>=4 and g.ok.sum()>=4: say(f'    {k}: 空振り {b(g[g.miss].e_cuff)} | 把持 {b(g[g.ok].e_cuff)}')
say('\n== 分解: 手 - 理想 = 狙い + 着く前に閉じる + 時間平均 + 追従（mm, x）')
F['t_aim']=F.aimx-F.ideal; F['t_early']=F.newx-F.aimx; F['t_avg']=F.cmd-F.newx; F['t_track']=F.hand-F.cmd; T=['t_aim','t_early','t_avg','t_track']; N=['狙い','着く前に閉じる','時間平均','追従']; X=F.dropna(subset=T)
F['t_avg5']=F.cmd-F.n5x; F['t_early5']=F.n5x-F.aimx
say(f'  使えた試行 {len(X)}（合計の誤差 {np.abs(X[T].sum(1)-X.e_cuff).max():.3f}）')
for c,n in zip(T+['e_cuff','t_early5','t_avg5'],N+['合計','(着く前: 直近5本平均で)','(時間平均: 直近5本平均で)']): e=F.dropna(subset=T); say(f'  {n}: 空振り {b(e[e.miss][c])} | 把持 {b(e[e.ok][c])} | 位置の中の差 {diff(e,c)}')
say('  12.5cm以外:',' | '.join(f'{n} {diff(X[X.pos!=12.5].assign(**{c:X[c]}),c)}' for c,n in zip(T,N)))
say('  12-24のみ:',' | '.join(f'{n} {diff(X[X.sess=="12-24"],c)}' for c,n in zip(T,N)))
U=D[D.ok&(D.sp!='train')].dropna(subset=['aimx','oyr']); V=D[D.ok&(D.sp=='train')].dropna(subset=['aimx','oyr'])
say(f'  教示での計画の狙い - 理想: 未学習 {b(U.aimx-U.ideal)}, 学習 {b(V.aimx-V.ideal)}; 計画の狙い - その人の手: 未学習 {b(U.aimx-U.hand)}, 学習 {b(V.aimx-V.hand)}')
say('\n== 1 傾き 手の高さ/履き口（mm/px）と、1とみなした教示の傾きに対する比')
def sl(d,y):
    d=d.dropna(subset=[y,'oyr']); f=lambda e: np.polyfit(e.oyr,e[y],1)[0]/p[0]; m=[f(d.iloc[rng.integers(0,len(d),len(d))]) for _ in range(600)]; return f'{f(d):.2f} [{np.percentile(m,2.5):.2f},{np.percentile(m,97.5):.2f}] n{len(d)}'
say('  実機の手',sl(F,'hand'),'| 実機の計画の狙い',sl(F,'aimx'),'| 未学習教示の計画の狙い',sl(U,'aimx'),'| 未学習教示の手',sl(U,'hand'),'| 学習教示の計画',sl(V,'aimx'))
say('  狙いのずれ（位置別, 全部の実機）',' '.join(f'{q}cm {b(g.t_aim)};' for q,g in F.groupby('pos')))
w=lambda d,y:(lambda e:np.polyfit(e.oyr-e.groupby('pos').oyr.transform('mean'),e[y]-e.groupby('pos')[y].transform('mean'),1)[0]/p[0])(d.dropna(subset=[y,'oyr']))
say(f'  同じ位置の中の傾きの比: 実機の手 {w(F,"hand"):.2f}, 実機の狙い {w(F,"aimx"):.2f}, 教示の手 {w(G,"hand"):.2f}, 未学習教示の計画 {w(U,"aimx"):.2f}')
say('\n== 3 閉じるタイミング: 3〜6ステップ前の計画が予定した閉じ - 実際の閉じ（ステップ, +は計画より早く閉じた）')
say(f'  空振り {b(F[F.miss].late)} | 把持 {b(F[F.ok].late)} | 差 {diff(F,"late")} | 教示（未学習, 人が閉じた時） {b(U.late)}'); e=F.dropna(subset=['late','t_early']); say(f'  早さと「着く前」の相関 {np.corrcoef(e.late,e.t_early)[0,1]:.2f}; 閉じる前10ステップの下降 空振り {b(F[F.miss].down)} 把持 {b(F[F.ok].down)} 教示 {b(G.down)}')
say('\n== 5 左手（履き口基準, 教示の把持で当てはめ）'); pl=np.polyfit(G.oyr,G.left,1); F['Lrel']=F.left-np.polyval(pl,F.oyr); pc=np.polyfit(G.oyr[G.leftc.notna()],G.leftc.dropna(),1); F['Lcrel']=F.leftc-np.polyval(pc,F.oyr0*0+F.oyr)
for c,l in (('Lrel','右が閉じる時の左手'),('Lcrel','左が閉じた時の左手')): say(f'  {l}: 空振り {b(F[F.miss][c])} | 把持 {b(F[F.ok][c])} | 差 {diff(F,c)}')
e=F.dropna(subset=['Lrel','t_aim','e_cuff']); M=np.c_[e.Lrel-e.groupby('pos').Lrel.transform('mean')]; say(f'  位置の中の相関 左手-右手のずれ {np.corrcoef(M[:,0],e.e_cuff-e.groupby("pos").e_cuff.transform("mean"))[0,1]:.2f}, 左手-狙い {np.corrcoef(M[:,0],e.t_aim-e.groupby("pos").t_aim.transform("mean"))[0,1]:.2f}')
F.to_csv(ME/'out/first2.csv',index=False,float_format='%.5g'); (ME/'out/analyse.txt').write_text('\n'.join(out)+'\n')
