"""B と D -> out/pred_*.npz（touch_countermeasure の入力 out/cache_* を使う）。引数: 対象の番号 mod 2"""
from pathlib import Path
import sys; TR=Path(__file__).resolve().parent
exec((TR.parent/'touch_countermeasure/coarse.py').read_text().split("def tf(")[0].replace('Path(__file__).resolve().parent',f"Path('{TR.parent/'touch_countermeasure'}')",1))
def hold(s):   # 学習用教示の保持中の接触
    o=[]
    for r,x in tr.iterrows():
        S0=state(r); w=S0[:,7 if s=='L' else 16]; a=(x.t0+5) if s=='L' else x.close+5; e=np.flatnonzero(w[a:]>.035); e=a+int(e[0])-5 if len(e) else len(S0)-1
        if e>a: o.append(EPT.apply(S0[a:e:5].astype(np.float64))[:,SD[s]]-bl(r)[SD[s]])
    return np.concatenate(o)
Hd={s:hold(s) for s in 'LR'}; ax=np.arange(90)%3
def f_str(c): return np.linalg.norm(c,axis=1,keepdims=True)
def f_res(c): return np.stack([c[:,ax==i].sum(1) for i in range(3)],1)
VT={s:np.linalg.svd(Hd[s],full_matrices=False)[2] for s in 'LR'}
FE={'強さ1':lambda c,s:f_str(c),'合力3':lambda c,s:f_res(c),'合力+強さ4':lambda c,s:np.c_[f_res(c),f_str(c)],**{f'主成分{k}':(lambda c,s,k=k:c@VT[s][:k].T) for k in (2,4,8,16)}}
if __name__=='__main__':
    raw_=np.load(TC/'out/cache_raw.npy') if (TC/'out/cache_raw.npy').exists() else None; arm=[*range(7),*range(9,16)]
    def pred(S): PL.empty_pattern=None; o=np.concatenate([PL(list(S[a:a+128].astype(np.float32)),[I[j] for j in ix[a:a+128]])[...,:18] for a in range(0,len(S),128)]).astype(np.float32); PL.empty_pattern=EPT; return o
    J=[('④',None)]+list(FE.items())+[(d,d) for d in ('D場所だけ','D向きだけ','D合力だけ','D合力以外')]; me=int(sys.argv[1])
    for q,(n,g) in enumerate(J):
        if q%3!=me: continue
        O=E_.copy()
        if n[0]=='D':
            m=((M.k=='a')&(M.d!='')).to_numpy(); z=M[(M.k=='a')&(M.d=='')]; o=z.reset_index().set_index(['run','w'])['index'].reindex(pd.MultiIndex.from_frame(M[m][['run','w']])).to_numpy(); sl=SD['L']; a=E_[o][:,sl]-own[m][:,sl]; e=E_[m][:,sl]-don[m][:,sl]; A3,E3=a.reshape(-1,30,3),e.reshape(-1,30,3); na,ne=np.linalg.norm(A3,axis=2,keepdims=True),np.linalg.norm(E3,axis=2,keepdims=True)
            sh=lambda r: np.tile(r,(1,30))/30
            v={'D場所だけ':(A3/np.maximum(na,1)*ne).reshape(-1,90),'D向きだけ':(E3/np.maximum(ne,1)*na).reshape(-1,90),'D合力だけ':a+sh(f_res(e)-f_res(a)),'D合力以外':e+sh(f_res(a)-f_res(e))}[n]; O[np.ix_(m,range(126,216))]=own[m][:,sl]+v; k=(M.k=='a').to_numpy(); P=np.zeros((len(M),50,18),np.float32); ix0=ix; ix=ix0[k]; P[k]=pred(O[k]); ix=ix0
        else:
            if g:
                for s in 'LR':
                    b=(don if s=='L' else own)[:,SD[s]]; f=g(E_[:,SD[s]]-b,s); X=g(Hd[s],s); W=np.linalg.lstsq(X,Hd[s],rcond=None)[0]; O[:,SD[s]]=b+f@W
            P=pred(O)
        np.savez(TR/f'out/pred_{n}.npz',p=P); print('済',n,flush=True)
