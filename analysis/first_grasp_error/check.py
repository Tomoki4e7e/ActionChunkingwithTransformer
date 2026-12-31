"""後から: 左の接触の効果の頑健性、強さの倍率への応答、左の高さとの関係、履き口の垂れ -> out/check.txt"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path
src=Path(__file__).with_name('touch.py').read_text().split("K=[];IN=[];IM=[]\nfor base,don")[0] if False else Path(__file__).with_name('swap.py').read_text().split("S={'左腕")[0]; exec(src)
out=[]; say=lambda *a:(print(*a),out.append(' '.join(map(str,a)))); LT=slice(126,216)
def b(v): v=np.asarray(v,float); v=v[np.isfinite(v)]; m=rng.choice(v,(3000,len(v))).mean(1); return f'{v.mean():+.1f} [{np.percentile(m,2.5):+.1f},{np.percentile(m,97.5):+.1f}] n{len(v)}'
at=pd.concat([pd.read_csv(R/'analysis/real_1224/regrasp/attempts.csv',low_memory=False),pd.read_csv(ME.parent/'regrasp_error_causes/out/attempts_1229.csv')]); L=at[(at.side=='L')&at.run.isin(F.index)].sort_values('close')
F['llab']=[(lambda g:g.label.iloc[-1] if len(g) else '-')(L[(L.run==r)&(L.close<=F.close[r])]) for r in F.index]; F['lc']=[(lambda g:g.close.iloc[-1] if len(g) else np.nan)(L[(L.run==r)&(L.close<=F.close[r])]) for r in F.index]; F['wait']=F.close-F.lc
F['good']=F.llab=='grasp'; mi,ok=F.miss.astype(bool),F.ok.astype(bool); say('右が閉じる時の左の把持ラベル: 空振り',F[mi].llab.value_counts().to_dict(),'把持',F[ok].llab.value_counts().to_dict()); say('左が閉じてから右が閉じるまで（ステップ） 空振り',b(F[mi].wait),'把持',b(F[ok].wait))
c0={r:st(r)[0][:20,LT].mean(0) for r in F.index}
for k in (10,20,30): F[f'c{k}']=[np.linalg.norm(st(r)[0][int(F.lc[r])+k,LT]-c0[r]) if F.lc[r]==F.lc[r] and F.lc[r]+k<=F.close[r] else np.nan for r in F.index]
def fe(d,c):
    d=d[(d.ok.astype(bool)|d.miss.astype(bool))].dropna(subset=[c]); f=lambda e:np.linalg.lstsq(np.c_[e.miss.astype(float),pd.get_dummies(e.pos).to_numpy(float)],e[c].astype(float),rcond=None)[0][0]; m=[f(d.iloc[rng.integers(0,len(d),len(d))]) for _ in range(500)]; return f'{f(d):+.1f} [{np.percentile(m,2.5):+.1f},{np.percentile(m,97.5):+.1f}] n{len(d)}'
for n,d in (('全部',F),('左がつかめている試行だけ',F[F.good])): say(n,'左が閉じてから k ステップ後の接触の強さの差（位置の中, 空振り-把持, /1000）:',' '.join(f'{k}後 {fe(d.assign(q=d[f"c{k}"]/1000),"q")}' for k in (10,20,30)),'| 右手のずれの差',fe(d,'e_cuff'),'| 左手の高さの差',fe(d,'Lrel'))
d=F[F.good].copy(); 
for a in ('c20','Lrel','Lcrel','e_cuff'): d[a+'_']=d[a]-d.groupby('pos')[a].transform('mean')
say('左がつかめた試行の位置内の相関: 左の接触-左の閉じた高さ %.2f, 左の接触-右手のずれ %.2f, 左の高さ-右手のずれ %.2f'%tuple(d[[x,y]].dropna().corr().iloc[0,1] for x,y in (('c20_','Lcrel_'),('c20_','e_cuff_'),('Lrel_','e_cuff_'))))
T=pd.read_csv(ME/'out/touch_swap.csv'); T=T[T.what=='左の接触だけ']; g=set(F.index[F.good])
for bs in ('miss','ok'): h=T[(T.base==bs)&T.run.isin(g)&T.donor.isin(g)]; say(f'入れ替え（両方とも左がつかめている） {bs}:',b(h.groupby('run').d.mean()))
K=[];IN=[];IM=[]
for r in F.index[F.good]:
    for l in (15,30):
        t=int(F.close[r])-l; a,ia=st(r)[0][t],im(r,t)
        for s in (0,.5,.75,1,1.25,1.5): v=a.copy(); v[LT]=c0[r]+s*(a[LT]-c0[r]); K.append((r,l,s)); IN.append(v); IM.append(ia)
X=[]
for i in range(0,len(IN),128):
    for c in PL(IN[i:i+128],IM[i:i+128]): j=np.flatnonzero(c[:,16]<.025); X.append(pos(c[j[0] if len(j) else 49,RA][None])[0][0])
D=pd.DataFrame(K,columns=['run','l','s']); D['x']=X; D=D.join(D[D.s==1].set_index(['run','l']).x.rename('x0'),on=['run','l']); D['d']=D.x-D.x0
say('左の接触を s 倍したときの狙いの変化:',' | '.join(f'{s}倍 {b(h.groupby("run").d.mean())}' for s,h in D.groupby('s')))
rs=(ME.parent/'real_1224/miss_1250/rim.py').read_text(); a=rs.index('def body'); z=rs.index('rows=[]'); exec(rs[a:z])
q=[]
for r in F.index:
    for k,t in (('s',5),('c',int(F.close[r])-12)):
        try: o,_=rim(cv2.cvtColor(im(r,t),cv2.COLOR_RGB2BGR)); q.append((r,k,o['droopR'],o['droopL'],o['mid']))
        except Exception: pass
q=pd.DataFrame(q,columns=['run','k','dR','dL','mid']).pivot(index='run',columns='k'); q.columns=[a+'_'+k for a,k in q.columns]; F=F.join(q)
say('履き口の右端の垂れ（px, +は中央より下）の差（位置の中, 空振り-把持）: 開始',fe(F,'dR_s'),'閉じる12前',fe(F,'dR_c'),'| 左端 開始',fe(F,'dL_s'),'12前',fe(F,'dL_c'))
F['leg']=(F.oxl0+F.oxr0)/2; dm=pd.read_csv(ME/'out/demo.csv'); dm['leg']=(dm.oxl0+dm.oxr0)/2; say('開始時の脚の中心 x px: 教示 %.1f (SD %.1f) 実機 %s | 空振り-把持'%(dm.leg.mean(),dm.leg.std(),F.groupby('sess').leg.mean().round(1).to_dict()),fe(F,'leg'))
F.to_csv(ME/'out/check.csv',float_format='%.5g'); (ME/'out/check.txt').write_text('\n'.join(out)+'\n')
rows=[]
for p in (5,7.5,10,12.5):
    g=F[(F.pos==p)&F.good]; A=list(g.index[g.miss.astype(bool)][:3]); B=list(g.index[g.ok.astype(bool)][:3]); row=[]
    for r in (A+[None]*3)[:3]+(B+[None]*3)[:3]:
        if r is None: row.append(np.zeros((200,300,3),np.uint8)); continue
        v=cv2.resize(cv2.cvtColor(cv2.convertScaleAbs(im(r,int(F.close[r])-2)[5:85,95:215],alpha=1.6,beta=15),cv2.COLOR_RGB2BGR),(300,200)); cv2.putText(v,f'{p} {"miss" if F.miss[r] else "OK"} {F.e_cuff[r]:+.0f}mm {r[-9:]}',(3,193),0,.5,(0,0,255),1); row.append(v)
    rows.append(np.hstack(row))
cv2.imwrite(str(ME/'out/sheet_first.jpg'),np.vstack(rows))
