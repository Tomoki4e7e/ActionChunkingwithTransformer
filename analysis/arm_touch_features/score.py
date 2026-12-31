"""python score.py -> out/score.txt, out/score.json。合否と比較の規則は README（学習前に固定）"""
from pathlib import Path
import json
AT=Path(__file__).resolve().parent
exec((AT.parent/'touch_countermeasure/score.py').read_text().split("names=[")[0].replace('Path(__file__).resolve().parent',f"Path('{AT}')",1))
A_=M[M.k=='a'].copy(); A_['row']=A_.index; z=A_[A_.d==''].set_index(['run','w']).row; e=A_[A_.d!='']; o=z.reindex(pd.MultiIndex.from_frame(e[['run','w']])).to_numpy(); er=e.row.to_numpy(); nn=np.arange(len(e)); real=(e.dom=='実機').to_numpy()
def allper(p):
    f=feats(p); q=per(f); b=p[o][:,:,16]<.025; j=np.where(b.any(1),b.argmax(1),49); d=pos(p[er][nn,j][:,RA])[:,0]-pos(p[o][nn,j][:,RA])[:,0]
    q['a_同時点_R']=pd.DataFrame({'r':e.run[real],'s':d[real]**2,'n':1.}).groupby('r').sum().to_numpy()
    g=f[f.k=='e']
    for l in ('slip','held'): h=g[g.d==l]; q['emv_'+l]=h.groupby('run').mv.agg(['sum','size']).to_numpy(float); q['eop_'+l]=h.groupby('run').openR.agg(['sum','size']).to_numpy(float)
    return q
names=[n for n in ('④','⑬','①pc4','②s1') if (AT/f'out/pred_{n}.npz').exists()]; Q={n:allper(np.load(AT/f'out/pred_{n}.npz')['p']) for n in names}; ix={k:np.random.default_rng(i).integers(0,len(v),(4000,len(v))) for i,(k,v) in enumerate(Q['④'].items())}; B={}
for n,q in Q.items():
    B[n]={k:(float(ty(k,v.sum(0))),ty(k,v[ix[k]].sum(1))) for k,v in q.items()}
    for r,a,b in (('c2','mv_empty','mv_grasp'),('e','emv_slip','emv_held')): B[n][r]=(B[n][a][0]/B[n][b][0],B[n][a][1]/B[n][b][1])
ci=lambda n,k:np.percentile(B[n][k][1],[2.5,97.5]); df=lambda n,m,k:(B[n][k][0]-B[m][k][0],*np.percentile(B[n][k][1]-B[m][k][1],[2.5,97.5]))
K=[('a_実機_L','a 左手 mm',1,1),('a_同時点_R','a 右手（時点をそろえる）mm',1,1),('b_実機','b 開口についていく量',1,2),('b_未使用','b 未使用教示',1,2),('c_L_empty','c 空振りで開く 左 %',100,0),('c_R_empty','c 空振りで開く 右 %',100,0),('c_L_grasp','c 把持で誤って開く 左 %',100,0),('c_R_grasp','c 把持で誤って開く 右 %',100,0),('c2','c2 空振り/把持の腕の移動',1,2),('d_1','d 右手の誤差（脚方向）mm',1,1),('d_3','d 右手の誤差（3次元）mm',1,1),('e','e 脱落/保持の腕の移動',1,2),('eop_slip','e 脱落後に開く %',100,0),('eop_held','e 保持中に開く %',100,0)]
out=['件数 '+str({k:len(v) for k,v in Q['④'].items()})]; say=lambda s:out.append(s)
for k,l,s,p in K: say(f'{l}: '+' | '.join(f'{n} {B[n][k][0]*s:.{p}f} [{ci(n,k)[0]*s:.{p}f},{ci(n,k)[1]*s:.{p}f}]' for n in names))
res={}
for n in names[2:]:
    v=lambda k:B[n][k][0]; d=lambda k:df(n,'④',k)
    r={'a':v('a_実機_L')<=9.1 and v('a_同時点_R')<=13.4,'b':d('b_実機')[2]>=0,'c':v('c_L_empty')>=.76 and v('c_R_empty')>=.78,'c誤':v('c_L_grasp')<=.14 and v('c_R_grasp')<=.12 and d('c_L_grasp')[1]<=0 and d('c_R_grasp')[1]<=0,'c2':v('c2')<=.66,'d':d('d_1')[1]<=0}; res[n]={k:bool(x) for k,x in r.items()}
    say(f'{n} 合否: '+' '.join(f'{k}{"○" if x else "×"}' for k,x in r.items())+(' → すべて合格' if all(r.values()) else ' → 実機に進まない' if not(r['a'] and r['c'] and r['c誤'] and r['c2']) else ' → 判断を仰ぐ'))
    for k,l,s,p in K: x=d(k); say(f'   {n}−④ {l}: {x[0]*s:+.{p}f} [{x[1]*s:+.{p}f},{x[2]*s:+.{p}f}]')
if len(names)==4:
    a,b='①pc4','②s1'; lo={'a_実機_L','a_同時点_R','c_L_grasp','c_R_grasp','c2','d_1','e'}; win,lose=[],[]
    for k,l,s,p in K:
        x=df(a,b,k); say(f'①−② {l}: {x[0]*s:+.{p}f} [{x[1]*s:+.{p}f},{x[2]*s:+.{p}f}]'); g=(x[2]<0) if k in lo else (x[1]>0); w=(x[1]>0) if k in lo else (x[2]<0)
        if g and k in ('b_実機','c_L_empty','c_R_empty','c2','d_1','e'): win.append(l)
        if w and k in ('a_実機_L','a_同時点_R','c_L_empty','c_R_empty','c_L_grasp','c_R_grasp','c2','d_1','e'): lose.append(l)
    keep=all(res[a][k] or not res[b][k] for k in res[b]); say(f'比較: ①に有利 {win} / 不利 {lose} / ②の合格項目を①も満たす {keep} → '+('①の方が良い（この2本では）' if win and not lose and keep else '情報を増やした効果は確認できない'))
(AT/'out/score.txt').write_text('\n'.join(out)+'\n'); (AT/'out/score.json').write_text(json.dumps(res,ensure_ascii=False)); print('\n'.join(out))
