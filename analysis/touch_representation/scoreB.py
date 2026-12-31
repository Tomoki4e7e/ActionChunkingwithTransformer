"""B, D の集計（腕だけ置き換え、a は時点をそろえた値）-> out/B.csv, out/B.txt"""
from pathlib import Path
TR=Path(__file__).resolve().parent
exec((TR.parent/'touch_countermeasure/score.py').read_text().split("names=[")[0].replace('Path(__file__).resolve().parent',f"Path('{TR.parent/'touch_countermeasure'}')",1))
Z=np.load(TR/'out/pred_④.npz')['p']; arm=[*range(7),*range(9,16)]; A=M[M.k=='a'].copy(); A['row']=A.index; z=A[A.d==''].set_index(['run','w']).row; e=A[A.d!='']; o=z.reindex(pd.MultiIndex.from_frame(e[['run','w']])).to_numpy(); er=e.row.to_numpy(); out=[]; say=lambda s:(print(s),out.append(s)); rows=[]
b=Z[o][:,:,16]<.025; j=np.where(b.any(1),b.argmax(1),49); n_=np.arange(len(e)); rx=lambda p,i:pos(p[i][n_,j][:,RA])[:,0]; lx=lambda p,i:pos(p[i][:,10,:7],'L')[:,0]
R0,L0=rx(Z,er)-rx(Z,o),lx(Z,er)-lx(Z,o); G={dm:(e.dom==dm).to_numpy() for dm in ('実機','未使用教示')}
def rms(d,k): g=pd.DataFrame({'r':e.run[k],'s':d[k]**2,'n':1.}).groupby('r').sum().to_numpy(); i=np.random.default_rng(0).integers(0,len(g),(2000,len(g))); m=np.sqrt(g[i,0].sum(1)/g[i,1].sum(1)); return np.sqrt(g[:,0].sum()/g[:,1].sum()),*np.percentile(m,[2.5,97.5])
q4=per(feats(Z)); bi={k:np.random.default_rng(1).integers(0,len(v),(2000,len(v))) for k,v in q4.items()}
for n in ('④','強さ1','合力3','合力+強さ4','主成分2','主成分4','主成分8','主成分16'):
    P=np.load(TR/f'out/pred_{n}.npz')['p']; p=Z.copy(); p[...,arm]=P[...,arm]; q=per(feats(p)); aL,aR=rms(lx(p,er)-lx(p,o),G['実機']),rms(rx(p,er)-rx(p,o),G['実機']); uL,uR=rms(lx(p,er)-lx(p,o),G['未使用教示']),rms(rx(p,er)-rx(p,o),G['未使用教示'])
    ci=lambda k,q=q:(ty(k,q[k].sum(0)),*np.percentile(ty(k,q[k][bi[k]].sum(1)),[2.5,97.5])); df=lambda k:np.percentile(ty(k,q[k][bi[k]].sum(1))-ty(k,q4[k][bi[k]].sum(1)),[2.5,97.5]); m=lambda k:ty(k,q[k][bi[k]].sum(1)); c2=(ci('mv_empty')[0]/ci('mv_grasp')[0],*np.percentile(m('mv_empty')/m('mv_grasp'),[2.5,97.5])); f=lambda t,s=1:f'{t[0]:.{s}f} [{t[1]:.{s}f},{t[2]:.{s}f}]'; F0=per(feats(P))
    say(f"{n}: a実機 左{f(aL)} 右{f(aR)} 未使用 左{uL[0]:.1f} 右{uR[0]:.1f} | b {f(ci('b_実機'),2)} | c2 {f(c2,2)} | d {f(ci('d_1'))} 差[{df('d_1')[0]:+.1f},{df('d_1')[1]:+.1f}] | 全出力に入れたとき c 空振り 左{ci('c_L_empty',F0)[0]*100:.0f} 右{ci('c_R_empty',F0)[0]*100:.0f} 把持 左{ci('c_L_grasp',F0)[0]*100:.0f} 右{ci('c_R_grasp',F0)[0]*100:.0f} | 条件 {'○' if aL[0]<=9.1 and aR[0]<=13.4 and c2[0]<=.66 else '×'}"); rows.append((n,aL[0],aR[0],c2[0],ci('d_1')[0]))
say('D 当たり方のどの部分が動かすか（④、別試行のものに替えたとき。相関は全部替えたときの動きと）'); 
for n in ('D場所だけ','D向きだけ','D合力だけ','D合力以外'):
    p=np.load(TR/f'out/pred_{n}.npz')['p']; l,r=lx(p,er)-lx(Z,o),rx(p,er)-rx(Z,o)
    say(f'  {n[1:]}: '+' | '.join(f"{dm} 左{rms(l,k)[0]:.1f} [{rms(l,k)[1]:.1f},{rms(l,k)[2]:.1f}]（{np.corrcoef(l[k],L0[k])[0,1]:+.2f}） 右{rms(r,k)[0]:.1f} [{rms(r,k)[1]:.1f},{rms(r,k)[2]:.1f}]（{np.corrcoef(r[k],R0[k])[0,1]:+.2f}）" for dm,k in G.items()))
pd.DataFrame(rows,columns=['名前','aL','aR','c2','d']).to_csv(TR/'out/B.csv',index=False,float_format='%.4g'); (TR/'out/B.txt').write_text('\n'.join(out)+'\n')
