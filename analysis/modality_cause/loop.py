"""段階5: 教示の画像と左手のまま、右腕の関節だけを④の指令（k=.01の平均）で進める模擬。45ステップ前から閉じるまで -> out/loop.csv"""
from base import *
Q=T[T.close>=45]; rs=list(Q.index); L=45; rows=[]; buf={r:[] for r in rs}; cur={}
for i in range(L):
    S_=[];I_=[]
    for r in rs:
        t=Q.close[r]-L+i; s=state(r)[t].copy()
        if i: s[RA]=cur[r]
        S_.append(s); I_.append(image(r,t))
    A=np.concatenate([PL([np.asarray(s,np.float32) for s in S_[a:a+128]],I_[a:a+128])[...,:18] for a in range(0,len(S_),128)])
    for r,q in zip(rs,A):
        buf[r].append(q); v=np.array([buf[r][j][i-j] for j in range(i+1)]); w=np.exp(-.01*np.arange(len(v))); cur[r]=((v*w[:,None]).sum(0)/w.sum())[RA]
        if i in (15,25,35,44): j=np.flatnonzero(q[:,16]<.025); rows.append((r,L-i,pos(q[j[0] if len(j) else 49,RA][None])[0][0],pos(cur[r][None])[0][0]))
pd.DataFrame(rows,columns=['r','l','plan','now']).to_csv(MG/'out/loop.csv',index=False,float_format='%.6g'); print('done')
