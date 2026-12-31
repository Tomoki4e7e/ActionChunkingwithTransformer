"""学習なしの候補を④で試す（触覚を粗くする入力の変換、腕とグリッパーで別の入力）-> out/pred_<候補>.npz"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path
TC=Path(__file__).resolve().parent
exec((TC.parent/'left_touch_cause/b.py').read_text().replace('Path(__file__).resolve().parent',f"Path('{TC.parent/'left_touch_cause'}')",1))
M=pd.read_csv(TC/'out/meta.csv',keep_default_na=False); S=np.load(TC/'out/cache_S.npy').astype(np.float64); I=np.load(TC/'out/cache_I.npy',mmap_mode='r'); ix=M.i.astype(int).to_numpy(); EPT=PL.empty_pattern; SD={'L':slice(126,216),'R':slice(36,126)}
base={}
def bl(r):
    if r not in base: base[r]=EPT.apply(state(r)[:20].astype(np.float64)).mean(0)
    return base[r]
E_=EPT.apply(S); own=np.array([bl(r) for r in M.run]); don=np.array([bl(d if k=='a' and d else r) for r,d,k in zip(M.run,M.d,M.k)])
tr=T[T.dom=='学習用教示']; U={};N0={}
for s,sl in SD.items():
    C=np.array([EPT.apply(state(r)[(c-20 if s=='L' else min(c+15,len(state(r))-1))].astype(np.float64))[sl]-bl(r)[sl] for r,c in tr.close.items()]); n=np.linalg.norm(C,axis=1); u=(C/n[:,None]).mean(0); U[s]=u/np.linalg.norm(u); N0[s]=np.median(n)
print('保持中の強さの中央値',N0)
def tf(sides,mode):
    O=E_.copy()
    for s in sides:
        sl=SD[s]; b=(don if s=='L' else own)[:,sl]; c=E_[:,sl]-b; n=np.linalg.norm(c,axis=1,keepdims=True)
        if mode=='強さ': O[:,sl]=b+n*U[s]
        elif mode=='半分': v=.5*c/np.maximum(n,1)+.5*U[s]; O[:,sl]=b+n*v/np.linalg.norm(v,axis=1,keepdims=True)
        elif mode=='有無': O[:,sl]=b+np.where(n>.3*N0[s],N0[s],0)*U[s]
    return O.astype(np.float32)
def pred(S): PL.empty_pattern=None; o=np.concatenate([PL(list(S[a:a+128]),[I[j] for j in ix[a:a+128]])[...,:18] for a in range(0,len(S),128)]).astype(np.float32); PL.empty_pattern=EPT; return o
sv=lambda n,p: np.savez(TC/f'out/pred_{n}.npz',p=p); raw_=np.load(TC/'out/pred_④.npz')['p']; arm=[*range(7),*range(9,16)]
def mix(p): o=raw_.copy(); o[...,arm]=p[...,arm]; return o
for n,sd,m in (('G左を強さだけ','L','強さ'),('G左を半分ならす','L','半分'),('G左を有無だけ','L','有無'),('G両手を強さだけ','LR','強さ'),('G両手を有無だけ','LR','有無')):
    p=pred(tf(sd,m)); sv(n,p)
    if '半分' not in n: sv('A'+n[1:]+'(腕のみ)',mix(p))
print('済')
