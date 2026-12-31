import sys; sys.dont_write_bytecode=True
from pathlib import Path
LC=Path(__file__).resolve().parent
_b=(LC.parent/'modality_cause/base.py').read_text().replace('Path(__file__).resolve().parent',f"Path('{LC.parent/'modality_cause'}')",1); exec(_b)
def last_close(w,c):
    b=np.flatnonzero(w[:c+1]>=.025); return int(b[-1])+1 if len(b) else 0
T['t0']=[last_close(state(r)[:,7],T.close[r]) for r in T.index]; T['day']=[r[:10] if T.dom[r]!='実機' else str(F.set_index('run').sess[r]) for r in T.index]; T=T[(T.close-T.t0)>=20]
_r=np.random.default_rng(2); REF={p:[state(d)[T.close[d]-20][LT] for d in _r.permutation(g.index)[:5]] for p,g in T[T.dom=='学習用教示'].groupby('pos')}
def raw(S_,I_,bs=128): return np.concatenate([PL([np.asarray(s,np.float32) for s in S_[a:a+bs]],I_[a:a+bs])[...,:18] for a in range(0,len(S_),bs)])
def ends(A): j=np.array([(np.flatnonzero(q[:,16]<.025)[:1].tolist() or [49])[0] for q in A]); return pos(A[:,10,:7],'L')[:,0],pos(A[np.arange(len(A)),j][:,RA])[:,0]
