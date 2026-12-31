"""後から: 提供元も再抽出した区間、位置別、教示で左の接触パターンが右の高さをどれだけ言い当てるか、図 -> out/final.txt, fig1, fig2"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path; import numpy as np,pandas as pd
ME=Path(__file__).resolve().parent; R=ME.parents[1]; sys.path[:0]=[str(R/'src')]
from regrasp_reach_eval import demo_episodes
rng=np.random.default_rng(0); out=[]; say=lambda *a:(print(*a),out.append(' '.join(map(str,a))))
G=pd.read_csv(ME/'out/check.csv').set_index('run'); D=pd.read_csv(ME/'out/control.csv'); D=D[D.what!='元']; A=D.groupby(['what','run','don','donor']).d.mean().reset_index(); A['pos']=A.run.map(G.pos)
def con(a,wr,wd): w=a.run.map(wr).to_numpy()*a.donor.map(wd).to_numpy(); o=(a.don=='ok').to_numpy(); return a.d.to_numpy(),w,o
def two(a,n=800):
    # 同じ位置の試行を再抽出（受け手・提供元の両方）。受け手の中の差を平均
    runs=sorted(set(a.run)|set(a.donor)); ix={r:i for i,r in enumerate(runs)}; ri,di=a.run.map(ix).to_numpy(),a.donor.map(ix).to_numpy(); d,ok=a.d.to_numpy(),(a.don=='ok').to_numpy(); N=len(runs)
    def f(w):
        W=w[di]; s=lambda m:(np.bincount(ri[m],d[m]*W[m],N),np.bincount(ri[m],W[m],N)); (p,q),(u,v)=s(ok),s(~ok); g=(q>0)&(v>0)&(w>0); return np.sum(w[g]*(p[g]/q[g]-u[g]/v[g]))/w[g].sum()
    m=[f(np.bincount(rng.integers(0,N,N),minlength=N).astype(float)) for _ in range(n)]; return f(np.ones(N)),*np.nanpercentile(m,[2.5,97.5])
s=lambda t:f'{t[0]:+.1f} [{t[1]:+.1f},{t[2]:+.1f}]'; C={}
say('把持の試行の入力 - 空振りの試行の入力（狙い x mm, 受け手と提供元の両方を再抽出）')
for w in ('左の接触','パターンだけ','強さだけ','左手側','左手側+左の接触'): C[w]=two(A[A.what==w]); say(f'  {w}: {s(C[w])}')
for p in (5,10,12.5): say(f'  {p}cm: 左手側+左の接触 {s(two(A[(A.what=="左手側+左の接触")&(A.pos==p)]))}, 左の接触 {s(two(A[(A.what=="左の接触")&(A.pos==p)]))}')
say('  7.5cmは空振り1本、15cmは空振り1本なので位置別は出さない'); say('  7.5・15cmを除く:',s(two(A[(A.what=="左手側+左の接触")&A.pos.isin([5,10,12.5])])))
# 教示: 左の接触パターン -> 右の高さ
dm=pd.read_csv(ME/'out/demo.csv').set_index('run'); V=[];Y=[];I=[];S_=[];P=[]
for sp in ('train','test','eval'):
    for e in demo_episodes(R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb',sp):
        if e['name'] not in dm.index or not dm.ok[e['name']] or not np.isfinite(dm.oyr[e['name']]): continue
        S=np.asarray(e['S'],float); v=S[int(dm.close[e['name']])-20,126:216]-S[:5,126:216].mean(0); n=np.linalg.norm(v); 
        if n<3000: continue
        V.append(v/n); Y.append(dm.hand[e['name']]); I.append(-2.58*dm.oyr[e['name']]+528); S_.append(sp); P.append(e['pos'])
V,Y,I,S_,P=map(np.array,(V,Y,I,S_,P)); tr=S_=='train'; mu=V[tr].mean(0)
def ridge(X,y,l): return np.linalg.solve(X.T@X+l*np.eye(X.shape[1]),X.T@(y-y.mean())),y.mean()
rv=[]
for r in G.index:
    d=pd.read_csv(R/'output/online'/r/'inference.csv',usecols=[f'observed_{i}' for i in range(126,216)]).to_numpy(); v=d[int(G.close[r])-20]-d[:20].mean(0); rv.append(v/np.linalg.norm(v))
rv=np.array(rv); g=G.good.astype(bool).to_numpy(); mi=G.miss.astype(bool).to_numpy()
for l in (.1,1.): 
    w,m=ridge(V[tr]-mu,Y[tr],l); f=(V[~tr]-mu)@w+m; q=(rv-mu)@w+m; e=pd.DataFrame(dict(q=q,pos=G.pos.to_numpy(),mi=mi))[g]; e['q']-=e.groupby('pos').q.transform('mean'); say(f'教示: 左の接触パターンから右の手の高さを予測（罰則{l}）: 未学習教示の相関 {np.corrcoef(f,Y[~tr])[0,1]:.2f} n{(~tr).sum()}; 実機の同じ位置の中で 空振り-把持 の予測の差 {e.q[e.mi].mean()-e.q[~e.mi].mean():+.1f} mm')
d=np.load if False else None
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':15,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False}); B,O,K='#2a78d6','#eb6834','#6b6a63'
def b(v): v=np.asarray(v,float); v=v[np.isfinite(v)]; m=rng.choice(v,(4000,len(v))).mean(1); return v.mean(),*np.percentile(m,[2.5,97.5])
F=pd.read_csv(ME/'out/first2.csv'); fig,ax=plt.subplots(figsize=(8,6.4)); T=[('合計\n（手−理想）','e_cuff'),('計画の\n狙い','t_aim'),('着く前に\n閉じる','t_early'),('古い予測\nとの平均','t_avg'),('指令と\n手の差','t_track')]; F=F.dropna(subset=['t_aim','e_cuff'])
for i,(n,c) in enumerate(T):
    for j,(m,co,l) in enumerate(((F.miss.astype(bool),O,'空振り 27試行'),(F.ok.astype(bool),B,'把持 44試行'))):
        t=b(F[c][m]); x=i+(j-.5)*.38; ax.bar(x,t[0],.35,color=co,label=l if i==0 else None); ax.plot([x,x],t[1:],color='#222',lw=2); ax.text(x,(t[2] if t[0]>=0 else t[1])+(.6 if t[0]>=0 else -.6),f'{t[0]:+.0f}',ha='center',va='bottom' if t[0]>=0 else 'top',fontsize=14,weight='bold')
ax.axhline(0,color='#888',lw=1); ax.set_xticks(range(5),[x[0] for x in T],fontsize=13); ax.set_ylabel('脚の上向きのずれ（mm）'); ax.legend(frameon=False,loc='upper right',fontsize=13); ax.set_title('空振りとの差が出るのは、接近の途中に\n作られた古い予測の部分',loc='left',fontsize=17); ax.set_ylim(-22,27); fig.text(.01,.005,'右の4つを足すと左端の合計になる。線は95%区間。',fontsize=12,color='#555'); fig.tight_layout(rect=(0,.03,1,1)); fig.savefig(ME/'fig1_breakdown.png',dpi=130)
fig,ax=plt.subplots(figsize=(8,6)); L=[('左手側 + 左の触覚','左手側+左の接触',O),('左の触覚だけ','左の接触',O),('左手側だけ\n（画像+左腕の関節）','左手側',O),('左の触覚の強さだけ','強さだけ',K)]
for i,(n,k,c) in enumerate(L): t=[-x for x in C[k]]; ax.barh(-i,t[0],.6,color=c); ax.plot([t[2],t[1]],[-i,-i],color='#222',lw=2); ax.text(max(t[1],0)+.8,-i,f'{t[0]:.0f} mm',va='center',fontsize=16,weight='bold')
ax.axvline(0,color='#888',lw=1); ax.set_yticks([-i for i in range(4)],[x[0] for x in L]); ax.set_xlabel('空振りの試行の値を入れたとき、把持の試行の値より\n右手の計画が上へずれる量（mm）'); ax.set_title('左手の情報だけで、右手の計画が上へずれる',loc='left',fontsize=17); ax.set_xlim(-3,36); fig.text(.01,.005,'線は95%区間。記録の入力を入れ替えた計算で、実機の結果ではない。',fontsize=12,color='#555'); fig.tight_layout(rect=(0,.03,1,1)); fig.savefig(ME/'fig2_left_input.png',dpi=130)
(ME/'out/final.txt').write_text('\n'.join(out)+'\n')
