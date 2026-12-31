"""2: 指令と実測の差。関節ごと、左右、日別、速度別、空振り/把持 -> out/track.txt"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
ME=Path(__file__).resolve().parent; R=ME.parents[1]; sys.path.insert(0,str(R/'analysis/real_1224/ensemble_cause'))
from common import pos,RA; import numpy as np,pandas as pd
F=pd.read_csv(ME/'out/first2.csv').set_index('run'); LA=slice(0,7)
def one(r):
    d=pd.read_csv(R/'output/online'/r/'inference.csv',usecols=[f'observed_{i}' for i in range(36)]+[f'predicted_{i}' for i in range(18)]); O=d[[f'observed_{i}' for i in range(18)]].to_numpy(); P=d[[f'predicted_{i}' for i in range(18)]].to_numpy(); Q=d[[f'observed_{i}' for i in range(18,36)]].to_numpy(); c=int(F.close[r]); o=[]
    for s,a in (('R',RA),('L',LA)):
        k=np.arange(5,c-1); H,C=pos(O[:,a],s),pos(P[:,a],s); v=np.r_[[9]*5,np.linalg.norm(C[5:]-C[:-5],axis=1)/5]; vx=np.r_[[0]*5,(C[5:,0]-C[:-5,0])/5]
        for n,m in (('全部',v>-1),('遅い<0.5',v<.5),('速い>3',v>3),('最後の6',np.arange(len(v))>=c-7)):
            i=k[m[k]]
            if len(i)<3: continue
            q=np.rad2deg(P[i][:,a]-O[i+1][:,a]).mean(0); e=(C[i]-H[i+1]).mean(0); z=P[i][:,a].copy(); z[:,5:]=O[i+1][:,a][:,5:]; w=(pos(z,s)-H[i+1]).mean(0)[0]; o.append((r,s,n,*e,e[0]-w,*q,*Q[i][:,a].mean(0)))
    return o
if __name__=='__main__':
    with ProcessPoolExecutor(6) as ex: T=pd.DataFrame([x for y in ex.map(one,F.index) for x in y],columns=['run','s','k','x','y','z','x67']+[f'q{i}' for i in range(1,8)]+[f't{i}' for i in range(1,8)])
    T=T.join(F[['sess','ok','miss','pos']],on='run'); T.to_csv(ME/'out/track.csv',index=False,float_format='%.4g'); out=[]
    for (s,k),g in T.groupby(['s','k'],sort=False): out.append(f'{s} {k} n{len(g)}: 指令-実測 x {g.x.mean():+.1f} (SD {g.x.std():.1f}, 関節6,7の分 {g.x67.mean():+.1f}) y {g.y.mean():+.1f} z {g.z.mean():+.1f} | 関節差(度) '+' '.join(f'{g[f"q{i}"].mean():+.2f}' for i in range(1,8))+' | 外部トルク '+' '.join(f'{g[f"t{i}"].mean():+.2f}' for i in range(1,8)))
    for se,g in T[(T.s=='R')&(T.k=='最後の6')].groupby('sess'): out.append(f'右 最後の6 {se}: x {g.x.mean():+.1f} j6 {g.q6.mean():+.2f} j7 {g.q7.mean():+.2f} | 空振り {g[g.miss].x.mean():+.1f} 把持 {g[g.ok].x.mean():+.1f}')
    print('\n'.join(out)); (ME/'out/track.txt').write_text('\n'.join(out)+'\n')
