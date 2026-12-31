"""後から: 左の触覚と右手の高さの関係は、教示の日や接触前の基準値の違いか、接触の型か -> out/touch_day.txt"""
import os; os.environ['OMP_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='4'
from pathlib import Path
exec(Path(__file__).with_name('tab.py').read_text()); import csv
R=A_.parent; P=R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'; T=pd.concat([F.assign(dom='実機'),DD.assign(dom=np.where(DD.sp=='train','学習用教示','未使用教示'))]).set_index('run'); C={};B={}
for sp in ('train','test','eval'):
    s=np.load(P/sp/'robot_states.npy',mmap_mode='r')
    for i,x in enumerate(csv.DictReader((P/sp/'episodes.csv').open())):
        n=x['episode']
        if n in T.index: c=int(T.close[n]); C[n]=np.mean([s[i,c-l,126:216] for l in (10,20,30)],0); B[n]=np.array(s[i,:20,126:216]).mean(0)
cols=[f'observed_{i}' for i in range(126,216)]
for r in F.run: c=int(T.close[r]); q=pd.read_csv(R/'output/online'/r/'inference.csv',usecols=cols,nrows=c+1)[cols].to_numpy(); C[r]=q[[c-10,c-20,c-30]].mean(0); B[r]=q[:20].mean(0)
z=np.load(R/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/dataset_stats.npz')['qpos_std'][126:216]; C=np.array([C[r] for r in T.index])/z; B=np.array([B[r] for r in T.index])/z
day=np.array([r[:10] if T.dom[r]!='実機' else str(T.sess[r]) for r in T.index]); ps=T.pos.to_numpy()
def cen(a,g): a=np.array(a,float); [a.__setitem__(g==q,a[g==q]-a[g==q].mean(0)) for q in set(g)]; return a
def cv(A,t,grp,lam=100):
    p=np.zeros(len(t))
    for q in set(grp): m=grp==q; a=A[~m]; p[m]=A[m]@a.T@np.linalg.solve(a@a.T+lam*np.eye(len(a)),t[~m])
    return p
def ci(p,t): i=rng.integers(0,len(t),(2000,len(t))); c=[np.corrcoef(p[k],t[k])[0,1] for k in i]; return f'{np.corrcoef(p,t)[0,1]:+.2f} [{np.percentile(c,2.5):+.2f},{np.percentile(c,97.5):+.2f}]'
for k,m in (('学習用教示',(T.dom=='学習用教示').to_numpy()),('教示すべて',(T.dom!='実機').to_numpy()),('実機',(T.dom=='実機').to_numpy())):
    say(f'{k} n{m.sum()} 日ごと {pd.Series(day[m]).value_counts().sort_index().to_dict()}'); g=np.array([f'{a}_{b}' for a,b in zip(ps,day)])
    for n in ('hand','left','cuff'):
        y=T[n].to_numpy(float)[m]; t=cen(y,ps[m]); u=np.arange(m.sum()); gm=g[m]; keep=np.array([(gm==q).sum()>2 for q in gm]); td=cen(y,gm)[keep]
        say(f'  触覚→{dict(hand="右手",left="左手",cuff="開口")[n]}の高さ 相関: 全体 {ci(cv(cen(C[m],ps[m]),t,u),t)} | 接触前の基準値だけ {ci(cv(cen(B[m],ps[m]),t,u),t)} | 基準値を引いた接触 {ci(cv(cen((C-B)[m],ps[m]),t,u),t)} | 別の日で当てはめ {ci(cv(cen(C[m],ps[m]),t,day[m]),t) if len(set(day[m]))>1 else "-"} | 同じ日・同じ位置の中 {ci(cv(cen(C[m],gm)[keep],td,np.arange(keep.sum())),td)} n{keep.sum()} | 日の違いが占める割合 {1-td.var()/t[keep].var():.2f}')
(MG/'out/touch_day.txt').write_text('\n'.join(out)+'\n')
