"""5 別モデルの実機記録で、直後の触覚の押し s_L がその後の D を予測するか（各モデル自身の重みで計算）-> out/other_<i>.csv"""
from b import *
import json,glob,re
i0=int(sys.argv[1]); C={}
for p in sorted(glob.glob(str(R/'output/online/eval_*/run.json'))):
    n=Path(p).parent.name
    if 'miss' in n or 'switch' in n: continue
    C.setdefault(json.load(open(p))['ckpt_path'],[]).append(n)
used=set(T.index); keys=sorted(C); k=keys[i0]; M=Planner(R/k if not str(k).startswith('/') else k,'cuda:0'); rng=np.random.default_rng(0); rows=[]; ns=[n for n in C[k] if n not in used]
if len(ns)>60: ns=sorted(rng.choice(ns,60,replace=False))
for n in ns:
    p=float(re.search(r'_([0-9.]+)cm',n).group(1)); S=st(n)[0]; rc=np.flatnonzero(S[:,16]<.025); lc=np.flatnonzero(S[:,7]<.025)
    if p not in REF or not len(rc) or not len(lc): continue
    c=int(rc[0]); t0=last_close(S[:,7],c)
    if c-t0<20: continue
    t=t0+5; a,im_=S[t],image(n,t); B=[a]
    for v in REF[p]: s=a.copy(); s[LT]=v; B.append(s)
    A=M([np.asarray(s,np.float32) for s in B],[im_]*6)[...,:18]; l,q=ends(A); L=pos(S[[t,c],:7],'L')[:,0]; rows.append((k,n,p,l[0]-l[1:].mean(),q[0]-q[1:].mean(),L[0],L[1]-L[0]))
D=pd.DataFrame(rows,columns=['k','r','pos','sL','sR','L0','D']); D.to_csv(LC/f'out/other_{i0}.csv',index=False,float_format='%.5g')
for c in ('sL','sR','D','L0'): D[c]-=D.groupby('pos')[c].transform('mean')
V=D[['sL','D']].to_numpy(); m=[np.corrcoef(V[j].T)[0,1] for j in rng.integers(0,len(V),(1000,len(V)))] if len(V)>5 else [np.nan]
print(f'{k[-75:]} | 使う記録 n{len(D)} | s_L と D の相関 {np.corrcoef(V.T)[0,1]:+.2f} [{np.percentile(m,2.5):+.2f},{np.percentile(m,97.5):+.2f}] | s_L SD {D.sL.std():.1f} D SD {D.D.std():.1f}' if len(D)>5 else f'{k[-60:]} n{len(D)} 少ない')
