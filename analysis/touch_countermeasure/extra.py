"""後から: (1) a の右手を「元の計画で閉じる時点」にそろえた値（閉じる時刻の変化を除く） (2) 触覚の水増しの有無の対（対の差） -> out/extra.txt"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path
src=(Path(__file__).with_name('score.py')).read_text().split("names=[")[0]; exec(src)
names=[p.stem[5:] for p in sorted((TC/'out').glob('pred_*.npz'))]; out=[]; say=lambda s:(print(s),out.append(s)); V={}
A=M[(M.k=='a')].copy(); A['row']=A.index; z=A[A.d==''].set_index(['run','w']).row; e=A[A.d!='']; o=z.reindex(pd.MultiIndex.from_frame(e[['run','w']])).to_numpy()
for n in names:
    p=np.load(TC/f'out/pred_{n}.npz')['p']; b=p[o][:,:,16]<.025; j=np.where(b.any(1),b.argmax(1),49); r=np.arange(len(e)); d=pos(p[e.row.to_numpy()][r,j][:,RA])[:,0]-pos(p[o][r,j][:,RA])[:,0]; b2=p[e.row.to_numpy()][:,:,16]<.025; j2=np.where(b2.any(1),b2.argmax(1),49)
    t=[]
    for dm in ('実機','未使用教示'):
        k=(e.dom==dm).to_numpy(); g=pd.DataFrame({'r':e.run[k],'s':d[k]**2,'n':1.}).groupby('r').sum().to_numpy(); i=np.random.default_rng(0).integers(0,len(g),(2000,len(g))); m=np.sqrt(g[i,0].sum(1)/g[i,1].sum(1)); V[n,dm]=(np.sqrt(g[:,0].sum()/g[:,1].sum()),m); t.append(f'{dm} {V[n,dm][0]:.1f} [{np.percentile(m,2.5):.1f},{np.percentile(m,97.5):.1f}]')
    say(f'{n}: 右手（時点をそろえる） '+' '.join(t)+f' | 閉じる時刻の変化 {np.sqrt(((j2-j)[(e.dom=="実機").to_numpy()]**2).mean()):.1f}ステップ')
D=pd.read_csv(TC/'out/score.csv').set_index('名前'); Q={n:per(feats(np.load(TC/f'out/pred_{n}.npz')['p'])) for n in ('③offset(OFF16K)','場所augだけ','強さaugだけ','強さ場所aug+除去(⑤)')}
for n in list(Q)[1:]:
    s=[]
    for k in ('a_実機_L','a_実機_R','b_実機','c_L_empty','c_R_empty','d_1','d_3'):
        x,y=Q['③offset(OFF16K)'][k],Q[n][k]; i=np.random.default_rng(1).integers(0,len(x),(2000,len(x))); m=ty(k,y[i].sum(1))-ty(k,x[i].sum(1)); s.append(f'{k} {ty(k,y.sum(0))-ty(k,x.sum(0)):+.2f} [{np.percentile(m,2.5):+.2f},{np.percentile(m,97.5):+.2f}]')
    say(f'③ -> {n}: '+' | '.join(s))
(TC/'out/extra.txt').write_text('\n'.join(out)+'\n')
