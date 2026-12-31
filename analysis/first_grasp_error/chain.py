"""1回目の閉じの分解に必要な量 -> out/first.csv, out/demo.csv（GPU。閉じる前55ステップだけ計画を作り直す）"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path
ME=Path(__file__).resolve().parent; R=ME.parents[1]; sys.path[:0]=[str(R/'src'),str(R/'analysis/real_1224/ensemble_cause'),str(R/'analysis/regrasp_attention')]
from common import pos,RA; import numpy as np,pandas as pd,cv2; cv2.setNumThreads(2)
from regrasp_reach_eval import Planner,demo_episodes; from replay import CK; from opening import opening
PL=Planner(CK,'cuda:0'); E=pd.read_csv(ME.parent/'regrasp_error_causes/out/errors.csv'); E=E[E.n==1]; rows=[]
def one(S,img,c,bgr):
    ts=np.arange(max(c-55,0),c+1); C=np.concatenate([PL(list(S[ts[a:a+64]].astype(np.float32)),[img(t) for t in ts[a:a+64]])[...,:18] for a in range(0,len(ts),64)]); X=pos(C[...,RA]); w=C[:,:,16]
    o=[opening(bgr(k)) for k in range(c-5,c-2)]; o=[x for x in o if x is not None]; o=np.median(o,0) if o else np.full(4,np.nan); o0=opening(bgr(0)); o0=np.full(4,np.nan) if o0 is None else o0; i=lambda t:int(t-ts[0]); A=[]
    for t in range(c-6,c-2):
        j=np.flatnonzero(w[i(t)]<.025); A.append((*X[i(t),j[0]],t+1+j[0]-c) if len(j) else (np.nan,)*4)
    A=np.array(A); k5=[X[i(c-1)-a,a] for a in range(5)]; f=lambda l: [x for x in [np.flatnonzero(w[i(c-l)]<.025)] if len(x)]; q=dict(close=c,oxl=o[0],oyl=o[1],oxr=o[2],oyr=o[3],oyl0=o0[1],oyr0=o0[3],oxl0=o0[0],oxr0=o0[2],late=np.nanmean(A[:,3]) if np.isfinite(A).any() else np.nan)
    for v,z in enumerate('xyz'): q['aim'+z]=np.nanmean(A[:,v]) if np.isfinite(A).any() else np.nan; q['new'+z]=X[i(c-1),0,v]; q['n5'+z]=np.mean([x[v] for x in k5])
    for l in (10,20,30,45):
        j=f(l); q[f'aimx{l}']=X[i(c-l),j[0][0],0] if j and i(c-l)>=0 else np.nan
    return q
for e in E.itertuples():
    p=R/'output/online'/e.run; d=pd.read_csv(p/'inference.csv',usecols=[f'observed_{i}' for i in range(216)]+[f'predicted_{i}' for i in range(18)]+['step']); S=d[[f'observed_{i}' for i in range(216)]].to_numpy(); K=d[[f'predicted_{i}' for i in range(18)]].to_numpy(); c=int(e.close)
    B=lambda t: cv2.imread(str(p/'inputs'/f'{int(d.step[t]):06d}.png')); H=pos(S[:c+1,RA]); q=one(S,lambda t: cv2.cvtColor(B(t),cv2.COLOR_BGR2RGB),c,B); cm=pos(K[c-1:c,RA])[0]; L=pos(S[c:c+1,:7],'L')[0]
    lc=np.flatnonzero(S[:c+1,7]<.025); q.update(run=e.run,sess=e.sess,pos=e.pos,ok=e.ok,miss=e.miss,ex=e.rx,ey=e.ry,ez=e.rz,hand=H[c,0],handy=H[c,1],handz=H[c,2],cmd=cm[0],cmdy=cm[1],cmdz=cm[2],left=L[0],leftc=pos(S[lc[0]:lc[0]+1,:7],'L')[0][0] if len(lc) else np.nan,lcl=lc[0] if len(lc) else np.nan,down=H[c,0]-H[c-10,0]); rows.append(q)
pd.DataFrame(rows).to_csv(ME/'out/first.csv',index=False,float_format='%.5g'); rows=[]
at=pd.read_csv(R/'analysis/real_1224/regrasp/attempts.csv',low_memory=False); at=at[(at.side=='R')&(at.n==1)]
for sp in ('train','test','eval'):
    for e in demo_episodes(R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb',sp):
        a=at[(at.run==e['name'])&(at.src=='demo_'+sp)]
        if not len(a): continue
        a=a.iloc[0]; S=np.asarray(e['S'],float); c=int(a.close)
        if c<56: continue
        q=one(S,lambda t:np.asarray(e['img'](t)),c,lambda t: cv2.cvtColor(np.asarray(e['img'](t)),cv2.COLOR_RGB2BGR)); lc=np.flatnonzero(S[:c+1,7]<.025); H=pos(S[c-10:c+1,RA]); q.update(run=e['name'],sp=sp,pos=e['pos'],ok=a.label=='grasp',label=a.label,hand=H[-1,0],handy=H[-1,1],handz=H[-1,2],left=pos(S[c:c+1,:7],'L')[0][0],leftc=pos(S[lc[0]:lc[0]+1,:7],'L')[0][0] if len(lc) else np.nan,down=H[-1,0]-H[0,0]); rows.append(q)
D=pd.DataFrame(rows); D.to_csv(ME/'out/demo.csv',index=False,float_format='%.5g'); print(len(D))
