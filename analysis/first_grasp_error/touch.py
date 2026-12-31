"""後から: 左の触覚の効果を「基準値（開始時の無接触の値）」と「接触（基準との差）」に分ける。計画への効果と、実際の違い -> out/touch.txt"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path
src=Path(__file__).with_name('swap.py').read_text().split("S={'左腕")[0]; exec(src)
from regrasp_reach_eval import demo_episodes; from tactile_empty_pattern import EmptyPattern
out=[]; say=lambda s:(print(s),out.append(s)); LT=slice(126,216); RT=slice(36,126)
def b(v): v=np.asarray(v,float); v=v[np.isfinite(v)]; m=rng.choice(v,(3000,len(v))).mean(1); return f'{v.mean():+.1f} [{np.percentile(m,2.5):+.1f},{np.percentile(m,97.5):+.1f}] n{len(v)}'
ba=lambda r:st(r)[0][:20,36:216].mean(0); K=[];IN=[];IM=[]
for base,don in (('miss','ok'),('ok','miss')):
    for r in F.index[F[base].astype(bool)]:
        ds=F.index[(F.pos==F.pos[r])&F[don].astype(bool)]
        if not len(ds): continue
        for l in (15,30,45):
            t=int(F.close[r])-l; a,ia=st(r)[0][t],im(r,t); K.append((base,r,r,l,'元',True)); IN.append(a); IM.append(ia)
            for d in rng.permutation(ds)[:4]:
                q=st(d)[0][int(F.close[d])-l]; A,B=ba(r)[90:],ba(d)[90:]; same=F.sess[r]==F.sess[d]
                for w,v in (('左の触覚 生の値',q[LT]),('左の基準値だけ',a[LT]-A+B),('左の接触だけ',A+q[LT]-B)): s=a.copy(); s[LT]=v; K.append((base,r,d,l,w,same)); IN.append(s); IM.append(ia)
                s=a.copy(); s[RT]=a[RT]-ba(r)[:90]+ba(d)[:90]; K.append((base,r,d,l,'右の基準値だけ',same)); IN.append(s); IM.append(ia)
X=[]
for i in range(0,len(IN),128):
    for c in PL(IN[i:i+128],IM[i:i+128]): j=np.flatnonzero(c[:,16]<.025); X.append(pos(c[j[0] if len(j) else 49,RA][None])[0][0])
D=pd.DataFrame(K,columns=['base','run','donor','lead','what','same']); D['x']=X; D=D.join(D[D.what=='元'].set_index(['base','run','lead']).x.rename('x0'),on=['base','run','lead']); D['d']=D.x-D.x0; D.to_csv(ME/'out/touch_swap.csv',index=False,float_format='%.5g')
for base,l in (('miss','空振りの場面 <- 把持の試行'),('ok','把持の場面 <- 空振りの試行')):
    say(l)
    for w in ('左の触覚 生の値','左の基準値だけ','左の接触だけ','右の基準値だけ'):
        g=D[(D.base==base)&(D.what==w)]; say(f'  {w}: {b(g.groupby("run").d.mean())} | 段階 '+' '.join(f'{k}前 {h.groupby("run").d.mean().mean():+.1f}' for k,h in g.groupby('lead'))+' | 同じ日の試行だけ '+b(g[g.same].groupby('run').d.mean())+' | 別の日 '+b(g[~g.same].groupby('run').d.mean()))
# 実際の違い
u=EmptyPattern(R/'log/tactile_empty_pattern/both.npz').sides['left'][0]; rows=[]
def feats(S,c,k): 
    z=S[:20,126:216].mean(0) if k else S[:5,126:216].mean(0); o={}
    for l in (15,30,45): v=S[max(c-l,0),126:216]-z; o[f'n{l}']=np.linalg.norm(v); o[f'e{l}']=np.linalg.norm(v-(v@u)*u); o[f'w{l}']=S[max(c-l,0),7]*1000
    return z,o
Z={}
for r in F.index: S=st(r)[0].astype(float); z,o=feats(S,int(F.close[r]),1); Z[r]=z; rows.append(dict(run=r,**o))
T=pd.DataFrame(rows).set_index('run').join(F[['pos','sess','ok','miss','e_cuff','Lrel']]); Dm=pd.read_csv(ME/'out/demo.csv').set_index('run'); zd={}; dr=[]
for sp in ('train','test'):
    for e in demo_episodes(R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb',sp):
        if e['name'] in Dm.index: S=np.asarray(e['S'],float); z,o=feats(S,int(Dm.close[e['name']]),0); zd[e['name']]=z; dr.append(dict(run=e['name'],sp=sp,**o))
dr=pd.DataFrame(dr); M=np.array([zd[n] for n in dr.run[dr.sp=='train']]); mu,sd=M.mean(0),M.std(0)
T['off']=[np.sqrt((((Z[r]-mu)/sd)**2).mean()) for r in T.index]; te=[np.sqrt((((zd[n]-mu)/sd)**2).mean()) for n in dr.run[dr.sp=='test']]
say(f'\n左の基準値の、学習教示からのずれ（チャンネル平均, 標準偏差の倍数）: 未学習教示 {np.mean(te):.2f} | '+' '.join(f'{s} {g.off.mean():.2f}' for s,g in T.groupby('sess'))+f' | 空振り {b(T[T.miss.astype(bool)].off)} 把持 {b(T[T.ok.astype(bool)].off)}')
P=np.array([Z[r] for r in T.index]); say('日ごとの基準値の平均どうしの距離（counts） '+' '.join(f'{a}-{c} {np.linalg.norm(P[(T.sess==a).to_numpy()].mean(0)-P[(T.sess==c).to_numpy()].mean(0)):.0f}' for a,c in (('12-23','12-24'),('12-24','12-29')))+f'; 教示の日内ばらつき {np.linalg.norm(sd):.0f}; 教示平均との距離 '+' '.join(f'{s} {np.linalg.norm(P[(T.sess==s).to_numpy()].mean(0)-mu):.0f}' for s in ('12-23','12-24','12-29')))
w=lambda c,y,by=['pos']:(lambda e:np.corrcoef(e[c]-e.groupby(by)[c].transform('mean'),e[y]-e.groupby(by)[y].transform('mean'))[0,1])(T)
for l in (15,30,45): say(f'左の接触 {l}前: 強さ 空振り {b(T[T.miss.astype(bool)][f"n{l}"])} 把持 {b(T[T.ok.astype(bool)][f"n{l}"])} 学習教示 {b(dr[dr.sp=="train"][f"n{l}"])} | 右手のずれとの位置内の相関 {w(f"n{l}","e_cuff"):+.2f}（位置と日の中 {w(f"n{l}","e_cuff",["pos","sess"]):+.2f}） | 左が閉じている割合 {(T[f"w{l}"]<25).mean():.2f}')
T.to_csv(ME/'out/touch.csv',float_format='%.5g'); (ME/'out/touch.txt').write_text('\n'.join(out)+'\n')
