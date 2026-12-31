"""頑健性の確認と図 -> out/final.txt, fig1_error_by_attempt.png, fig2_left_hand.png"""
from pathlib import Path; import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
ME=Path(__file__).resolve().parent; rng=np.random.default_rng(0); out=[]
def say(*a): s=' '.join(map(str,a)); print(s); out.append(s)
J=[f.name for f in fm.fontManager.ttflist if any(k in f.name for k in ('CJK JP','IPA','TakaoP','Noto Sans JP','VL'))]; say('font',J[:1]); plt.rcParams.update({'font.family':J[0] if J else 'sans-serif','font.size':15,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
def b(v): v=np.asarray(v,float); v=v[np.isfinite(v)]; m=rng.choice(v,(4000,len(v))).mean(1); return v.mean(),*np.percentile(m,[2.5,97.5]),len(v)
fmt=lambda t:f'{t[0]:+.1f} [{t[1]:+.1f},{t[2]:+.1f}] n{t[3]}'
Q=pd.read_csv(ME/'out/cycles2.csv'); L=pd.read_csv(ME/'out/left.csv'); P=L.pivot(index=['run','n','ok','lead','dl'],columns='what',values='x').reset_index(); P['a']=P['空振り後<-1回目の左']-P['空振り後 元']; P['b']=P['1回目<-空振り後の左']-P['1回目 元']; P['tot']=P['1回目 元']-P['空振り後 元']
f=Q[Q.n==1].set_index('run'); off=[r for r in f.index if r.endswith('5cm_06') and '_5cm' in r or r.endswith('trial_7.5cm_3')]
for nm,d in (('全試行',P),(f'靴下が大きく動いた試行を除く {[x[-8:] for x in off]}',P[~P.run.isin(off)]),('12.5cmのみ',P[P.run.str.contains('12.5cm')]),('2回目のみ',P[P.n==2]),('1回目が空振りの試行のみ',P[P.run.map(f.miss)])):
    g=d.groupby('run')[['a','b','tot','dl']].mean(); say(nm,'| 左を戻す',fmt(b(g.a)),'| 左を入れる',fmt(b(g.b)),'| 元の差（1回目-空振り後）',fmt(b(g.tot)),f'| 左手の差 {g.dl.mean():+.0f} mm | 割合 {g.a.sum()/g.tot.sum():.2f} | 中央値 {g.a.median():+.1f}')
for r in ('eval_m4hs_switch_12.5cm_02','eval_m4hs_switch_12.5cm_04'):
    g=Q[Q.run==r].sort_values('n'); say(r[-9:],'左手の高さの変化',(g.left_mm-g.left_mm.iloc[0]).round(0).tolist(),'右手',(g.hx-g.hx.iloc[0]).round(0).tolist(),'履き口の右端 px',g.oyr.round(0).tolist())
P=P[P.run.map(f.miss).astype(bool)]
C=dict(right='#2a78d6',left='#eb6834',cuff='#6b6a63')
# fig1
G=[('1回目\n把持',(Q.n==1)&Q.ok),('1回目\n空振り',(Q.n==1)&Q.miss),('2回目\n空振り',(Q.n==2)&Q.prevmiss&Q.miss),('3回目以降\n空振り',(Q.n>2)&Q.prevmiss&Q.miss)]
fig,ax=plt.subplots(figsize=(8,6.2)); 
for i,(n,m) in enumerate(G):
    v=Q[m].groupby('run').ex.mean(); t=b(v); ax.scatter(i+rng.uniform(-.13,.13,len(v)),v,s=26,color=C['right'],alpha=.3,lw=0); ax.errorbar(i+.27,t[0],[[t[0]-t[1]],[t[2]-t[0]]],fmt='o',color=C['right'],ms=10,lw=3,capsize=6); ax.text(i+.36,t[0],f'{t[0]:+.0f}',va='center',fontsize=17,weight='bold')
ax.axhline(0,color='#888',lw=1); ax.set_xticks(range(4),[f'{n}\n({Q[m].run.nunique()}試行)' for n,m in G]); ax.set_xlim(-.4,3.8); ax.set_ylabel('成功時の位置からのずれ（mm、+は脚の上）'); ax.set_title('右手のずれは1回目からあり、\n回を重ねるほど脚の上へ広がる',loc='left',fontsize=18); fig.text(.01,.005,'点は試行ごとの平均。丸とひげは平均と95%区間。',fontsize=12,color='#555'); fig.tight_layout(rect=(0,.03,1,1)); fig.savefig(ME/'fig1_error_by_attempt.png',dpi=130)
# fig2
w=Q.join(f[['hx','left_mm','cuff_mm','miss']],on='run',rsuffix='1'); w=w[(w.n>1)&w.prevmiss&w.miss1]
fig,(a,c)=plt.subplots(2,1,figsize=(8,10.5)); 
for i,(n,k,co) in enumerate((('左手','left_mm','left'),('履き口（右端）','cuff_mm','cuff'),('右手','hx','right'))):
    for j,(m,h) in enumerate(((w.n==2,'2回目'),(w.n>2,'3回目以降'))):
        t=b((w[k]-w[k+'1'])[m].groupby(w.run[m]).mean()); y=-(i+j*.38); a.barh(y,t[0],.34,color=C[co],alpha=1 if j==0 else .55); a.plot(t[1:3],[y,y],color='#222',lw=2); a.text(t[2]+1,y,f'{h} {t[0]:+.0f} mm',va='center',fontsize=14)
a.set_yticks([-.19,-1.19,-2.19],['左手','履き口\n（右端）','右手']); a.set_xlim(0,60); a.set_xlabel('1回目の空振りの時からの上昇（mm）'); a.set_title('空振りの後、靴下をつかんだ左手だけが大きく上がる',loc='left',fontsize=17)
R=pd.read_csv(ME/'out/region.csv'); K=['run','n','lead']; o=R[R.what=='元のまま'].set_index(K).x; R=R.join(o.rename('x0'),on=K); R=R[R.run.map(f.miss).astype(bool)]; B=[('すべての入力',b(P.groupby('run').tot.mean()),'#6b6a63'),('左手側（画像+左腕の関節）',b(P.groupby('run').a.mean()),C['left'])]
for n,l in (('靴下と脚の画像','靴下と脚（画像）'),('右手側の画像+右腕の関節','右手側（画像+右腕の関節）')): e=R[R.what==n]; B.append((l,b((e.x-e.x0).groupby(e.run).mean()),C['cuff'] if '靴下' in n else C['right']))
for i,(n,t,co) in enumerate(B): c.barh(-i,-t[0],.6,color=co); c.plot([-t[1],-t[2]],[-i,-i],color='#222',lw=2); c.text(-t[1]+1,-i,f'{-t[0]:.0f} mm',va='center',fontsize=15,weight='bold')
c.set_yticks([-i for i in range(4)],[x[0].replace('（','\n（') for x in B]); c.set_xlim(-3,45); c.axvline(0,color='#888',lw=1); c.set_xlabel('1回目の接近の値に戻すと、右手の計画が下がる量（mm）'); c.set_title('右手の計画を上げている主な入力は左手側',loc='left',fontsize=17)
say('下図',[(x[0],fmt(x[1])) for x in B]); fig.text(.01,.005,'1回目が空振りだった試行。線は95%区間。下図は記録の入力を入れ替えた計算で、実機の結果ではない。',fontsize=11.5,color='#555'); fig.tight_layout(rect=(0,.025,1,1)); fig.savefig(ME/'fig2_left_hand.png',dpi=130); (ME/'out/final.txt').write_text('\n'.join(out)+'\n')
