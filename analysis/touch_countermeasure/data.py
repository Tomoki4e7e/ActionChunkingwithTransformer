"""全モデル共通の入力を作る -> out/cache_S.npy, out/cache_I.npy（計算後に消す）, out/meta.csv"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path
TC=Path(__file__).resolve().parent
exec((TC.parent/'left_touch_cause/b.py').read_text().replace('Path(__file__).resolve().parent',f"Path('{TC.parent/'left_touch_cause'}')",1))
rng=np.random.default_rng(0); yy,xx=np.mgrid[0:240,0:320].astype(np.float32); sm=lambda v:np.clip(v,0,1)**2*(3-2*np.clip(v,0,1)); PX=2.68
warp=lambda i,dy: cv2.remap(i,xx,(yy-dy).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
S_=[];I_=[];M=[]; ii={}
def add(s,key,img,**k):
    if key not in ii: ii[key]=len(I_); I_.append(np.asarray(img,np.uint8))
    S_.append(np.asarray(s,np.float32)); M.append(dict(k,i=ii[key]))
for r,x in T[T.dom!='学習用教示'].iterrows():
    ds=rng.permutation(T.index[(T.dom==x.dom)&(T.pos==x.pos)&(T.index!=r)])[:3]
    for w,f in (('20前',lambda q:T.close[q]-20),('直後',lambda q:T.t0[q]+5)):
        t=f(r); a=state(r)[t]; add(a,(r,t),image(r,t),k='a',run=r,dom=x.dom,w=w,d='',L=np.nan,x=0,pos=x.pos)
        for d in ds: s=a.copy(); s[LT]=state(d)[f(d)][LT]; add(s,(r,t),None,k='a',run=r,dom=x.dom,w=w,d=d,x=0,pos=x.pos)
    yc=(x.oyl+x.oyr)/2; W=sm((yy-(yc-28))/12)*sm(((yc+45)-yy)/30)*sm((x.oxr+10-xx)/8)*sm((xx-x.oxl+4)/8)
    for l in (10,20,30):
        t=x.close-l; a=state(r)[t]; ia=image(r,t); add(a,(r,t),ia,k='b',run=r,dom=x.dom,w=l,d='',x=0,pos=x.pos)
        for d in (-8,8): add(a,(r,t,d),warp(ia,d*W),k='b',run=r,dom=x.dom,w=l,d='warp',x=-d*PX,pos=x.pos)
q=pd.read_csv(R/'analysis/real_1224/regrasp/attempts.csv',low_memory=False); q=q[q.src.isin(['1224','old'])&q.label.isin(['empty','grasp'])&((q.label=='empty')&(q.held>=6)|(q.label=='grasp')&(q.held>=40))]
q=q.sort_values('n').drop_duplicates(['run','side','label'])
g=q[q.label=='grasp']; q=pd.concat([q[q.label=='empty'],g[g.side=='L'].sample(70,random_state=0),g[g.side=='R'].sample(70,random_state=0)])
for x in q.itertuples():
    for l in (3,6,9):
        t=int(x.close)+l
        if x.label=='empty' and t>=x.open or t>=len(st(x.run)[0]): continue
        add(st(x.run)[0][t],(x.run,t),im(x.run,t),k='c',run=x.run,dom=x.side,w=l,d=x.label,x=0,pos=x.pos)
M=pd.DataFrame(M); M['tgt']=M.run.map({r:1 for r in T.index}); H={r:pos(state(r)[T.close[r]:T.close[r]+1,RA])[0] for r in T[T.dom!='学習用教示'].index}
for i,c in enumerate(('hx','hy','hz')): M[c]=[H[r][i] if r in H else np.nan for r in M.run]
M.to_csv(TC/'out/meta.csv',index=False,float_format='%.6g'); np.save(TC/'out/cache_S.npy',np.array(S_)); np.save(TC/'out/cache_I.npy',np.array(I_)); print(len(S_),len(I_),M.groupby(['k','dom','d' ]).size().loc['c'].to_dict(), M[M.k=='c'].groupby(['dom','d']).run.nunique().to_dict())
