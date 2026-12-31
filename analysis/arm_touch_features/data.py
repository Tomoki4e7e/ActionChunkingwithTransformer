"""評価の入力を作る（touch_countermeasure/data.py と同じ入力 + e 脱落後の入力）-> out/cache_S.npy, cache_I.npy, cache_C.npy（腕の特徴用の接触）, meta.csv"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path
AT=Path(__file__).resolve().parent; src=(AT.parent/'touch_countermeasure/data.py').read_text().replace('Path(__file__).resolve().parent',f"Path('{AT}')",1)
a,b='M.append(dict(k,i=ii[key]))','M=pd.DataFrame(M); '; assert src.count(a)==1 and src.count(b)==1
src=src.replace(a,'M.append(dict(k,i=ii[key],t=key[1]))'); one,two=src.split(b); exec(one)
# e: 右手で把持した後、閉じたまま指どうしの接触の型になった（脱落）5フレーム後 / 最後まで保持した試行の同じ経過時間
u=np.load(R/'log/tactile_empty_pattern/both.npz')['right_u']; RT_=slice(36,126); at=pd.read_csv(R/'analysis/real_1224/regrasp/attempts.csv',low_memory=False); at=at[at.src.isin(['1224','old'])]; sl,hd=[],[]
for x in at[(at.label=='grasp')&(at.side=='R')&(at.held>=13)].sort_values('n').drop_duplicates('run').itertuples():
    S0=st(x.run)[0]; c=int(x.close); raw_=S0[:,RT_].astype(float)-S0[:20,RT_].mean(0); ks=np.arange(c+15,max(int(x.open)-5,c+15),3)
    if not len(ks): continue
    w=np.array([raw_[k:k+5].mean(0) for k in ks]); n=np.linalg.norm(w,axis=1); f=(w@u/np.maximum(n,1)>.85)&(n>1500)
    if f.any(): sl.append((x,int(ks[f.argmax()])+5))
    else: hd.append(x)
el=int(np.median([t-int(x.close) for x,t in sl]))
for x,t,l in [(x,t,'slip') for x,t in sl]+[(x,int(x.close)+el,'held') for x in hd]:
    if t<min(int(x.open),len(st(x.run)[0])): add(st(x.run)[0][t],(x.run,t),im(x.run,t),k='e',run=x.run,dom='R',w=5,d=l,x=0,pos=getattr(x,'pos',''))
exec(b+two)
# 腕の特徴用: 過去だけで平滑化した触覚の接触 (行, 左右, 90)。替えた左は、替えた先の試行の基準値から
sys.path.insert(0,str(R/'src')); import arm_touch_act as AF; from residual_tactile import load_demos
P_={s:np.load(R/'log/tactile_empty_pattern/both.npz')[f'{s}_u'].astype(float) for s in ('left','right')}; DM={n.split('/',1)[1]:s for sp in ('test','eval') for n,s in load_demos(R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb',sp)}; CO={}
def con(r):
    if r not in CO: CO[r]=AF.raw_contact(DM[r] if r in DM else st(r)[0],P_)
    return CO[r]
C=[]
for r,t,d,k,w in zip(M.run,M.t,M.d,M.k,M.w):
    c=con(r)[int(t)].copy()
    if k=='a' and d: c[0]=con(d)[T.close[d]-20 if w=='20前' else T.t0[d]+5][0]
    C.append(c)
np.save(AT/'out/cache_C.npy',np.array(C,np.float32)); print('経過',el,M[M.k=='e'].groupby('d').run.nunique().to_dict(),'試行の種類',sum(r in DM for r in set(M.run)),'/',len(set(M.run)))
