"""指標 a〜d -> out/score.csv, out/score.txt"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,pandas as pd
TC=Path(__file__).resolve().parent; sys.path[:0]=[str(TC.parent/'real_1224/ensemble_cause')]
from common import pos,RA
M=pd.read_csv(TC/'out/meta.csv',keep_default_na=False,na_values={'hx':['','nan'],'hy':['','nan'],'hz':['','nan']}); rng=np.random.default_rng(0)
def feats(p):
    n=np.arange(len(p)); b=p[:,:,16]<.025; j=np.where(b.any(1),b.argmax(1),49); f=M[['k','run','dom','w','d','x']].copy(); f['L']=pos(p[:,10,:7],'L')[:,0]; R=pos(p[n,j][:,RA]); f['R']=R[:,0]; f['e1']=np.abs(R[:,0]-M.hx); f['e3']=np.linalg.norm(R-M[['hx','hy','hz']].to_numpy(float),axis=1)
    f['openR'],f['openL']=(p[:,:20,16]>.035).any(1),(p[:,:20,7]>.035).any(1); f['mv']=np.linalg.norm(pos(p[:,19,RA])-pos(p[:,0,RA]),axis=1); return f
def per(f):
    """指標 -> {試行: (分子, 分母)}"""
    o={}; a=f[f.k=='a']; z=a[a.d==''].set_index(['run','w'])[['L','R']]; e=a[a.d!=''].join(z,on=['run','w'],rsuffix='0'); 
    for dm,l in (('実機','実機'),('未使用教示','未使用')):
        for h in 'LR': g=e[e.dom==dm]; o[f'a_{l}_{h}']=((g[h]-g[h+'0'])**2).groupby(g.run).agg(['sum','size'])
    b=f[f.k=='b']; z=b[b.d==''].set_index(['run','w'])[['R']]; e=b[b.d=='warp'].join(z,on=['run','w'],rsuffix='0'); 
    for dm,l in (('実機','実機'),('未使用教示','未使用')): g=e[e.dom==dm]; o[f'b_{l}']=pd.DataFrame({'s':(g.R-g.R0)*g.x,'n':g.x**2}).groupby(g.run).sum()
    c=f[f.k=='c']
    for h in 'LR':
        for q in ('empty','grasp'): g=c[(c.dom==h)&(c.d==q)]; o[f'c_{h}_{q}']=g.groupby('run')['open'+h].agg(['max','size']).assign(size=1).astype(float)
    for q in ('empty','grasp'): g=c[(c.dom=='R')&(c.d==q)]; o[f'mv_{q}']=g.groupby('run').mv.agg(['sum','size'])
    g=b[(b.d=='')&(b.dom=='未使用教示')]; o['d_1']=g.groupby('run').e1.agg(['sum','size']); o['d_3']=g.groupby('run').e3.agg(['sum','size']); return {k:v.to_numpy(float) for k,v in o.items()}
ty=lambda k,v: np.sqrt(v[...,0]/v[...,1]) if k[:2]=='a_' else v[...,0]/v[...,1]
names=[p.stem[5:] for p in sorted((TC/'out').glob('pred_*.npz'))]; Q={n:per(feats(np.load(TC/f'out/pred_{n}.npz')['p'])) for n in names}; ix={k:rng.integers(0,len(v),(2000,len(v))) for k,v in Q['④'].items()}
rows=[]; B={n:{k:(ty(k,v.sum(0)),ty(k,v[ix[k]].sum(1))) for k,v in q.items()} for n,q in Q.items()}
for n in names:
    B[n]['c2']=(B[n]['mv_empty'][0]/B[n]['mv_grasp'][0],B[n]['mv_empty'][1]/B[n]['mv_grasp'][1])
for n in names:
    r={'名前':n}
    for k,(b,m) in B[n].items(): r[k]=b; r[k+'_lo'],r[k+'_hi']=np.percentile(m,[2.5,97.5]); d=m-B['④'][k][1]; r[k+'_dlo'],r[k+'_dhi']=np.percentile(d,[2.5,97.5])
    z=B['④']; v=lambda k:B[n][k][0]
    r['合否']=' '.join(f'{i}{"○" if t else "×"}' for i,t in (('1',v('a_実機_L')<=z['a_実機_L'][0]/2 and v('a_実機_R')<=z['a_実機_R'][0]/2),('2',r['b_実機_dhi']>=0 and r['b_未使用_dhi']>=0),('3',all(v(f'c_{h}_empty')>=z[f'c_{h}_empty'][0]-.1 and v(f'c_{h}_grasp')<=z[f'c_{h}_grasp'][0]+.05 for h in 'LR')),('4',v('c2')<=1.5*z['c2'][0]),('5',r['d_1_dlo']<=0 and r['d_3_dlo']<=0)))
    rows.append(r)
D=pd.DataFrame(rows); D.to_csv(TC/'out/score.csv',index=False,float_format='%.4g'); out=['件数 '+str({k:len(v) for k,v in Q['④'].items()})]
f=lambda r,k,s=1,p=1:f'{r[k]*s:.{p}f}[{r[k+"_lo"]*s:.{p}f},{r[k+"_hi"]*s:.{p}f}]'
for _,r in D.iterrows(): out.append(f"{r['名前']:<22} a実機 左{f(r,'a_実機_L')} 右{f(r,'a_実機_R')} 未使用 左{r['a_未使用_L']:.1f} 右{r['a_未使用_R']:.1f} | b 実機{f(r,'b_実機',1,2)} 未使用{f(r,'b_未使用',1,2)} | c 左 空{f(r,'c_L_empty',100,0)} 把{r['c_L_grasp']*100:.0f} 右 空{f(r,'c_R_empty',100,0)} 把{r['c_R_grasp']*100:.0f} | c2 {f(r,'c2',1,2)}({r['mv_empty']:.0f}/{r['mv_grasp']:.0f}) | d {f(r,'d_1')} 3次元{f(r,'d_3')} | {r['合否']}")
(TC/'out/score.txt').write_text('\n'.join(out)+'\n'); print('\n'.join(out))
