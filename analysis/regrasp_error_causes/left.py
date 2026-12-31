"""後から: 左手が上がったことの影響の確認（逆向きの入れ替え、対照、教示の分布）-> out/left.txt"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path
src=Path(__file__).with_name('region.py').read_text().split("for r,g in Q.groupby('run'):")[0].replace("import re,sys","import sys"); exec(src)
from regrasp_reach_eval import demo_episodes
out=[]
def say(*a): s=' '.join(map(str,a)); print(s); out.append(s)
def bmv(v): v=np.asarray(v,float); v=v[np.isfinite(v)]; m=rng.choice(v,(2000,len(v))).mean(1); return f'{v.mean():+.1f} [{np.percentile(m,2.5):+.1f},{np.percentile(m,97.5):+.1f}] n{len(v)}'
def hgt(q,s): return pos(np.asarray(q)[None],s)[0]
for r,g in Q.groupby('run'):
    g=g.sort_values('n'); re_=g[(g.n>1)&g.prevmiss]
    if not len(re_): continue
    re_=re_.iloc[np.unique(np.linspace(0,len(re_)-1,min(len(re_),6)).astype(int))]
    for x in re_.itertuples():
        for l in (6,10):
            t=int(x.close)-l; u=int(f.close[r])-l; S=st(r)[0]
            if x.topen<=l+3 or S[t,16]<.035 or not np.isfinite(x.oxr) or not np.isfinite(f.oxr[r]): continue
            ia,ib,ic=im(r,t),im(r,u),im(r,t-3); xl=int(min(x.oxl,f.oxl[r]))-6; a,b=S[t],S[u]; dl=hgt(a[:7],'L')[0]-hgt(b[:7],'L')[0]
            def L(p,q): z=p.copy(); z[:7]=q[:7]; return z
            for w,s,i in (('空振り後 元',a,ia),('空振り後<-1回目の左',L(a,b),comb(ia,ib,xl,0,'左')),('空振り後<-1回目の左 関節だけ',L(a,b),ia),('対照: 3ステップ前の左',L(a,S[t-3]),comb(ia,ic,xl,0,'左')),('1回目 元',b,ib),('1回目<-空振り後の左',L(b,a),comb(ib,ia,xl,0,'左'))): key.append((r,x.n,x.ok,l,w,dl)); IN.append(s); IM.append(i)
X=[]
for a in range(0,len(IN),128):
    for c in PL(IN[a:a+128],IM[a:a+128]): j=np.flatnonzero(c[:,16]<.025); X.append(pos(c[j[0] if len(j) else 15,RA][None])[0][0])
D=pd.DataFrame(key,columns=['run','n','ok','lead','what','dl']); D['x']=X; D.to_csv(ME/'out/left.csv',index=False,float_format='%.5g'); P=D.pivot(index=['run','n','lead','dl'],columns='what',values='x').reset_index()
say('左側（画像の帯 + 左腕の関節）の入れ替えによる右手の計画の閉じ位置の変化 x（mm, 試行平均）')
for w,b in (('空振り後<-1回目の左','空振り後 元'),('空振り後<-1回目の左 関節だけ','空振り後 元'),('対照: 3ステップ前の左','空振り後 元'),('1回目<-空振り後の左','1回目 元')):
    d=P[w]-P[b]; sl=-(d*P.dl).sum()/(P.dl**2).sum() if w!='1回目<-空振り後の左' else (d*P.dl).sum()/(P.dl**2).sum(); say(f'  {w}: {bmv(d.groupby(P.run).mean())} | 左手の高さの差 {P.dl.groupby(P.run).mean().mean():+.1f} mm, 左手1mmあたり {sl:+.2f} mm')
say(f'  元の差（空振り後 - 1回目）: {bmv((P["空振り後 元"]-P["1回目 元"]).groupby(P.run).mean())}')
# 教示: 右の閉じる時の左手の高さ（履き口基準、教示の把持できた最初の閉じで当てはめ）
att=pd.read_csv(R/'analysis/real_1224/regrasp/attempts.csv'); A=att[(att.side=='R')&att.src.str.startswith('demo')&(att.label!='short')]; rows=[]
for sp in ('train','test','eval'):
    for e in demo_episodes(R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb',sp):
        S=np.asarray(e['S'],float); HL=pos(S[:,:7],'L')[:,0]; HR=pos(S[:,RA])[:,0]; lc=np.flatnonzero(S[:,7]<.025)
        for a in A[(A.run==e['name'])&(A.src=='demo_'+sp)].itertuples():
            c=int(a.close); l0=lc[lc<=c]; rows.append(dict(sp=sp,run=e['name'],pos=e['pos'],n=a.n,label=a.label,hx=HR[c],left=HL[c],oyr=a.oyr,rise=HL[c]-HL[l0[0]] if len(l0) else np.nan))
B=pd.DataFrame(rows); T=B[(B.n==1)&(B.label=='grasp')].dropna(subset=['oyr']); 
def ols(d,xs): d=d.dropna(subset=xs+['hx']); return np.linalg.lstsq(np.c_[d[xs],np.ones(len(d))],d.hx,rcond=None)[0][:-1].round(2),len(d)
T=T.assign(cuff=-2.68*T.oyr); 
def cis(d,xs): g=d.reset_index(drop=True); return np.percentile([ols(g.iloc[rng.integers(0,len(g),len(g))],xs)[0] for _ in range(500)],[2.5,97.5],axis=0).round(2).tolist()
say('\n教示の右手の高さ ~ 左手（右が閉じる時点）+ 履き口: 学習',ols(T[T.sp=='train'],['left','cuff']),cis(T[T.sp=='train'],['left','cuff']),'未学習',ols(T[T.sp!='train'],['left','cuff']))
q=np.polyfit(T.oyr,T.left,1); B['Lrel']=B.left-np.polyval(q,B.oyr); Q['Lrel_d']=Q.Lx-np.polyval(q,Q.oyr); tr=B[B.sp=='train']
say(f'左手の、最初に閉じてから右が閉じるまでの上昇: 学習教示 中央値 {tr.rise.median():+.1f}, 95%点 {tr.rise.quantile(.95):+.1f}, 20 mm以上 {int((tr.rise>=20).sum())}/{tr.rise.notna().sum()}')
say(f'履き口基準の左手の高さ: 学習教示の5-95%点 {tr.Lrel.quantile(.05):+.0f}..{tr.Lrel.quantile(.95):+.0f}; 実機 1回目 中央値 {Q[Q.n==1].Lrel_d.median():+.0f}, 閉じ直し {Q[(Q.n>1)&Q.prevmiss].Lrel_d.median():+.0f}; 学習教示の95%点を超える閉じ: 1回目 {(Q[Q.n==1].Lrel_d>tr.Lrel.quantile(.95)).mean():.2f}, 閉じ直し {(Q[(Q.n>1)&Q.prevmiss].Lrel_d>tr.Lrel.quantile(.95)).mean():.2f}')
# 左の上昇はいつ起きるか
Z=[]
for r,g in Q.groupby('run'):
    g=g.sort_values('n').reset_index(drop=True); S=st(r)[0]; H=pos(S[:,:7],'L')[:,0]
    if not g.miss[0] or len(g)<2: continue
    c1=int(g.close[0]); c2=int(g.close[1]); o=c2-int(g.topen[1]); Z.append((r,H[o]-H[c1],H[c2]-H[o],(H[int(g.close.iloc[-1])]-H[c2]) if len(g)>2 else np.nan,g.hx[1]-g.hx[0],o-c1,H[c2]-H[c1]))
Z=pd.DataFrame(Z,columns=['run','closed','open','later','dR','nc','dL']); say(f'\n左手の上昇: 1回目の空振りで右が閉じている間（中央値{Z.nc.median():.0f}ステップ） {bmv(Z.closed)} | 右が開いてから2回目まで {bmv(Z.open)} | 2回目から最後の閉じまで {bmv(Z.later)}')
def cc(a,b): v=[np.corrcoef(x[a],x[b])[0,1] for x in (Z.sample(len(Z),replace=True,random_state=i) for i in range(1000))]; return f'{Z[[a,b]].corr().iloc[0,1]:+.2f} [{np.percentile(v,2.5):+.2f},{np.percentile(v,97.5):+.2f}] n{len(Z)}'
say('2回目の右手の移動と左手の上昇の相関（試行間）',cc('dL','dR'))
(ME/'out/left.txt').write_text('\n'.join(out)+'\n')
