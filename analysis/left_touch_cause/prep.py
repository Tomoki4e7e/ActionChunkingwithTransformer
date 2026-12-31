"""5 前処理（指どうしの接触の型の除去、左右とも）が関係を作っていないか -> out/prep.txt"""
from b import *
W=pd.read_csv(LC/'out/grasp.csv',index_col=0); out=[]; rng=np.random.default_rng(0)
def cc(v): m=[np.corrcoef(v[i].T)[0,1] for i in rng.integers(0,len(v),(1000,len(v)))]; return f'{np.corrcoef(v.T)[0,1]:+.2f} [{np.percentile(m,2.5):+.2f},{np.percentile(m,97.5):+.2f}] n{len(v)}'
EPT=PL.empty_pattern
for k in ('実機','学習用教示'):
    e=W[W.dom==k].dropna(subset=['sL','D']).copy(); A=np.array([state(r)[T.t0[r]+5] for r in e.index],np.float32); B=EPT.apply(A.copy()); b=np.array([state(r)[:20,LT].mean(0) for r in e.index]); e['rem']=np.linalg.norm((B-A)[:,LT],axis=1)/np.linalg.norm(A[:,LT]-b,axis=1)
    PL.empty_pattern=None; S_=[];I_=[]
    for r in e.index:
        a,i=state(r)[T.t0[r]+5],image(r,T.t0[r]+5); S_.append(a);I_.append(i)
        for v in REF[T.pos[r]]: s=a.copy(); s[LT]=v; S_.append(s);I_.append(i)
    l=ends(raw(S_,I_))[0].reshape(-1,6); PL.empty_pattern=EPT; e['raw']=l[:,0]-l[:,1:].mean(1)
    for c in ('sL','raw','D','rem'): e[c]-=0 if c=='rem' else e.groupby('pos')[c].transform('mean')
    lo=e[e.rem<=e.rem.median()]
    out.append(f'{k}: 除去された割合（左の接触に対する大きさ）中央値 {e.rem.median():.2f} 90% {e.rem.quantile(.9):.2f} | s_L と D: 除去あり {cc(e[["sL","D"]].to_numpy())} / 除去なし(生の値) {cc(e[["raw","D"]].to_numpy())} / 除去が小さい半分 {cc(lo[["sL","D"]].to_numpy())} | 除去の割合と s_L {cc(e[["rem","sL"]].to_numpy())}')
print('\n'.join(out)); (LC/'out/prep.txt').write_text('\n'.join(out)+'\n')
