"""空振りの周期ごとの量（B,C,D,E,F,G）-> out/cycles.csv。各行 = 右手の閉じ1回"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ME=Path(__file__).resolve().parent; R=ME.parents[1]; SP=Path(sys.argv[1]); sys.path[:0]=[str(R/'src'),str(R/'analysis/real_1224/ensemble_cause')]
from common import pos,RA; import numpy as np,pandas as pd,cv2; cv2.setNumThreads(1)
sys.path.insert(0,str(R/'analysis/regrasp_attention')); from opening import opening
E=pd.read_csv(ME/'out/errors.csv')
def one(r):
    g=E[E.run==r].sort_values('n'); d=pd.read_csv(R/'output/online'/r/'inference.csv',usecols=[f'observed_{i}' for i in range(216)]+[f'predicted_{i}' for i in range(18)]+['step']); S=d[[f'observed_{i}' for i in range(216)]].to_numpy(); K=d[[f'predicted_{i}' for i in range(9,16)]].to_numpy(); C=np.load(SP/f'plans/{r}.npz')['C']
    H=pos(S[:,RA]); HL=pos(S[:,:7],'L'); HC=pos(K); w=S[:,16]; T=len(S); im=lambda t: cv2.imread(str(R/'output/online'/r/'inputs'/f'{int(d.step[t]):06d}.png')); base=S[:5,36:216].mean(0); out=[]; p=None
    def op(t):
        o=[opening(im(k)) for k in range(max(t-2,0),min(t+1,T))]; o=[x for x in o if x is not None]; return np.median(o,0) if o else np.full(4,np.nan)
    def plan(t):          # 計画の中で最初に閉じる時点の手先。閉じなければ nan
        c=C[t,:,16]; j=np.flatnonzero(c<.025); return (pos(C[t,j[0],RA][None])[0],j[0]) if len(j) else (np.full(3,np.nan),-1)
    for a in g.itertuples():
        t=int(a.close); q=dict(run=r,sess=a.sess,pos=a.pos,n=a.n,ok=a.ok,miss=a.miss,prevmiss=a.prevmiss,close=t,ex=a.rx,ey=a.ry,ez=a.rz,edx=a.dx,edy=a.dy,edz=a.dz,hx=H[t,0],hy=H[t,1],hz=H[t,2])
        P=[plan(k) for k in range(max(t-6,0),max(t-2,1))]; q.update({f'pc{v}':np.nanmean([x[0][i] for x in P]) if any(x[1]>=0 for x in P) else np.nan for i,v in enumerate('xyz')},pj=np.mean([x[1] for x in P]))
        # F: 指令と実測（1ステップ後の実測）
        W=range(max(t-6,0),t); q.update({f'tr{v}':np.mean([HC[k,i]-H[min(k+1,T-1),i] for k in W]) for i,v in enumerate('xyz')},speed=np.linalg.norm(np.diff(H[max(t-6,0):t+1],axis=0),axis=1).mean())
        o=op(max(t-3,0)); q.update(oxl=o[0],oyl=o[1],oxr=o[2],oyr=o[3],ow=o[2]-o[0],otilt=o[3]-o[1])
        q.update(Lx=HL[t,0],Ly=HL[t,1],Lz=HL[t,2],Lclosed=S[t,7]<.025,Lt=np.linalg.norm(S[t,126:216]-base[90:]),Ltq=np.linalg.norm(S[t,18:25]))
        q['Rt']=np.linalg.norm(S[max(t-6,0):max(t-3,1),36:126].mean(0)-base[:90])
        q['Rtq']=np.linalg.norm(S[max(t-6,0):max(t-3,1),27:34].mean(0))
        if p is not None:
            o0,c0=int(p.open),int(p.close); o0=min(o0,T-1); q.update(topen=t-o0,openx=H[o0,0]-H[c0,0],openy=H[o0,1]-H[c0,1],openz=H[o0,2]-H[c0,2],back=H[t,0]-H[o0,0],minx=H[o0:t+1,0].min()-H[o0,0],away=(H[o0:t+1,1].min()-H[t,1]),path=np.linalg.norm(H[o0:t+1]-H[t],axis=1).max(),tclosed=o0-c0,dLx=HL[t,0]-HL[c0,0])
        else:
            z=max(t-40,0); q.update(away=H[z:t+1,1].min()-H[t,1],path=np.linalg.norm(H[z:t+1]-H[t],axis=1).max())
        p=a; out.append(q)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(6) as ex: Q=pd.DataFrame([x for y in ex.map(one,sorted(E.run.unique())) for x in y])
    Q.to_csv(ME/'out/cycles.csv',index=False,float_format='%.5g'); print(Q.shape); print(Q.describe().T[['count','mean','std','min','max']].round(1).to_string())
