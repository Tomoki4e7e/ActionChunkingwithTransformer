"""4 つかみ方 -> out/grasp.txt, out/sheet_*.jpg"""
from b import *
import torch; out=[]; say=lambda s:(print(s),out.append(s)); rng=np.random.default_rng(0)
X=pd.concat([pd.read_csv(LC/f'out/trace_{k}.csv') for k in ('実機','学習用教示','未使用教示')]); g0=X[X.a==5].set_index('r'); ge=X[X.l==0].set_index('r'); q=np.load(R/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/dataset_stats.npz')['qpos_std'][126:216]
from geometry import FK
fk=FK('v5'); W=T[['pos','dom','day','cuff']].copy(); W['sL']=g0.pl-g0.pl0; W['sR']=g0.pr-g0.pr0; W['L']=g0.L; W['Ly']=g0.Ly; W['Lz']=g0.Lz; W['D']=ge.L-g0.L
def Rm(Q):
    M=np.eye(4);k=0
    for F_,a,_ in fk.c['L']:
        M=M@F_
        if a is not None: u=a/np.linalg.norm(a);K=np.array([[0,-u[2],u[1]],[u[2],0,-u[0]],[-u[1],u[0],0]]);m=np.eye(4);m[:3,:3]=np.eye(3)+np.sin(Q[k])*K+(1-np.cos(Q[k]))*K@K;M=M@m;k+=1
    return M[:3,:3]
O={}
for r in W.index:
    s=state(r); t=T.t0[r]; a=s[t+5].astype(float); m=Rm(a[:7]); W.loc[r,['fx','fy','fz']]=m[:,0]; W.loc[r,['nx','ny','nz']]=m[:,1]; W.loc[r,'w']=a[7]*1000; W.loc[r,'v']=pos(s[[t-5,t+5]][:,:7],'L')[:,0]@[-1,1] if t>=5 else np.nan; b=s[:20,LT].mean(0); c=(a[LT]-b)/q; O[r]=c; W.loc[r,'str']=np.linalg.norm(c); tq=a[18:27]-s[:20,18:27].mean(0); W.loc[r,'tq']=np.linalg.norm(tq)
    o=opening(cv2.cvtColor(image(r,max(t-3,0)),cv2.COLOR_RGB2BGR)); W.loc[r,'ol']=-2.58*o[1] if o is not None else np.nan
W['off']=W.L-W.ol; W['off']-=W.off[W.dom=='学習用教示'].mean(); W.to_csv(LC/'out/grasp.csv',float_format='%.5g')
NM=dict(L='つかんだ位置(膝側+)',off='開口の左端から見た位置',Ly='左右の位置',Lz='上下の位置',w='閉じ幅 mm',v='閉じ前後の移動',str='触覚の強さ',tq='トルクの変化',fx='指の向きx',fz='指の向きz',nx='手の傾きx',nz='手の傾きz')
say('■ つかみ方: 平均（SD）と、直後の触覚の押し s_L・その後の D との相関（位置の中）')
def cc(v): m=[np.corrcoef(v[i].T)[0,1] for i in rng.integers(0,len(v),(1000,len(v)))]; return f'{np.corrcoef(v.T)[0,1]:+.2f} [{np.percentile(m,2.5):+.2f},{np.percentile(m,97.5):+.2f}]'
Z=W.copy()
for c in list(NM)+['sL','D']: Z[c]=W[c]-W.groupby(['dom','pos'])[c].transform('mean')
for c,n in NM.items():
    k=100 if c[0] in 'fn' else 1; say(f'  {n}: '+' | '.join(f'{d} {W[c][W.dom==d].mean()*k:.1f}（{Z[c][W.dom==d].std()*k:.1f}）s_L {cc(Z.loc[W.dom==d,[c,"sL"]].dropna().to_numpy())} D {cc(Z.loc[W.dom==d,[c,"D"]].dropna().to_numpy())}' for d in ('学習用教示','実機')))
def part(d,cs):
    e=Z[Z.dom==d].dropna(subset=cs+['sL','D']); V=e[['sL','D']+cs].to_numpy(); f=lambda v:np.corrcoef(*[v[:,j]-v[:,2:]@np.linalg.lstsq(v[:,2:],v[:,j],rcond=None)[0] for j in (0,1)])[0,1]; m=[f(V[rng.integers(0,len(V),len(V))]) for _ in range(1000)]; H=e[cs].to_numpy(); H=H@np.linalg.pinv(H.T@H)@H.T; y=e.sL.to_numpy(); p=y-(y-H@y)/(1-np.diag(H)); return f'{f(V):+.2f} [{np.percentile(m,2.5):+.2f},{np.percentile(m,97.5):+.2f}] n{len(V)} / つかみ方から s_L を当てる相関(1本抜き) {np.corrcoef(p,y)[0,1]:+.2f}'
cs=['L','off','Ly','Lz','w','v','tq','fx','fz','nx','nz']
for d in ('実機','学習用教示'): say(f'  つかみ方({len(cs)}項目)で補正した s_L と D の相関 {d}: {part(d,cs)}; 触覚の強さも加える: {part(d,cs+["str"])}')
A=W[W.dom=='実機']; z_=Z.loc[A.index]
for n,k in A.groupby('day'): say(f'  日別 {n} n{len(k)}: s_L と D の相関 {cc(z_.loc[k.index,["sL","D"]].to_numpy())}')
# どの taxel が s_L の大小を分けるか（せん断 x,y 法線 z）
C=np.array([O[r] for r in A.index]); 
for p in set(A.pos): C[A.pos==p]-=C[A.pos==p].mean(0)
co=np.array([np.corrcoef(C[:,j],z_.sL)[0,1] for j in range(90)]).reshape(30,3); say('  s_L と相関の大きい taxel: '+' '.join(f't{i:02d}{"xyz"[j]} {co[i,j]:+.2f}' for i,j in sorted(np.ndindex(30,3),key=lambda q:-abs(co[q]))[:10]))
U,S_,V=np.linalg.svd(C,full_matrices=False); say('  触覚の主成分（寄与率）と s_L の相関: '+' '.join(f'{(S_[i]**2/(S_**2).sum()):.2f}:{np.corrcoef(U[:,i],z_.sL)[0,1]:+.2f}' for i in range(6)))
def sheet(rs,p):
    o=[]
    for r in rs:
        i=image(r,T.t0[r]+5); y=int(np.clip(T.oyl[r],50,180)); x=int(np.clip(T.oxl[r],60,250)); c=cv2.resize(cv2.cvtColor(i,cv2.COLOR_RGB2BGR)[max(y-50,0):max(y-50,0)+100,x-60:x+60],None,fx=2.6,fy=2.6,interpolation=cv2.INTER_CUBIC); cv2.putText(c,f'{T.pos[r]:g}cm sL{Z.sL[r]:+.0f} D{Z.D[r]:+.0f}',(5,18),0,.55,(0,255,255),2); o.append(c)
    n=5; o+= [np.zeros_like(o[0])]*(-len(o)%n); cv2.imwrite(str(p),np.vstack([np.hstack(o[i:i+n]) for i in range(0,len(o),n)]))
lo,hi=[],[]
for p in sorted(set(A.pos)): e=z_[A.pos==p].sort_values('sL'); lo.append(e.index[0]); hi.append(e.index[-1])
de=[Z[(Z.dom=='学習用教示')&(W.pos==p)].sL.abs().idxmin() for p in sorted(set(A.pos))]; sheet(lo+hi+de,LC/'out/sheet_grasp.jpg')
(LC/'out/grasp.txt').write_text('\n'.join(out)+'\n')
