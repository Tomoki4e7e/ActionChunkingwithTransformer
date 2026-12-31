"""1 読み取り -> out/read.txt"""
from common2 import *
out=[]; say=lambda *a:(print(*a),out.append(' '.join(map(str,a))))
S=[];I=[];Y=[];G=[];SP=[]; dm=pd.read_csv(ME/'out/demo.csv').set_index('run')
for sp in ('train','test','eval'):
    for e in demo_episodes(R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb',sp):
        if e['name'] not in dm.index: continue
        c=int(dm.close[e['name']]); base=np.asarray(e['S'][:5,LT],float).mean(0)
        for l in (3,8,14,20,27,35):
            i=np.asarray(e['img'](c-l)); o=opening(cv2.cvtColor(i,cv2.COLOR_RGB2BGR))
            if o is None: continue
            S.append(e['S'][c-l]); I.append(i); Y.append(o[3]); G.append(e['name']); SP.append(sp)
Y=np.array(Y); G=np.array(G); tr=np.array(SP)=='train'; _,B,H=run_(S,I); S=np.array(S)
SC=[s for s in scenes((5,10,20)) if op(s[1],s[4]) is not None]; rs=[st(s[1])[0][s[4]] for s in SC]; _,rB,rH=run_(rs,[im(s[1],s[4]) for s in SC]); rs=np.array(rs); ry=np.array([op(s[1],s[4])[3] for s in SC])
g=np.unique(G[tr],return_inverse=True)[1]%5
def fit(X,ls=(1e-3,1e-2,1e-1,1,10)):
    X=X[tr].astype(np.float32); y=Y[tr]; mu,sd=X.mean(0),X.std(0)+1e-3; Z=(X-mu)/sd; K0=Z@Z.T; tr_=K0.trace()/len(K0)
    def a(ix,l): return np.linalg.solve(K0[np.ix_(ix,ix)]+l*tr_*np.eye(len(ix)),y[ix]-y[ix].mean())
    b=min((np.mean([np.abs(K0[np.ix_(np.flatnonzero(g==k),np.flatnonzero(g!=k))]@a(np.flatnonzero(g!=k),l)+y[g!=k].mean()-y[g==k]).mean() for k in range(5)]),l) for l in ls)[1]
    w=Z.T@a(np.arange(len(y)),b); return lambda A:((A.astype(np.float32)-mu)/sd)@w+y.mean()
AJ=np.r_[0:7,9:16]; LF=np.r_[0:7,126:216]; D=pd.DataFrame(SC,columns=['kind','run','c','l','t']); D['y']=ry; D['miss']=D.run.map(F.miss).astype(bool); D['pos']=D.run.map(F.pos); T=dict(run=G[~tr],y=Y[~tr])
for n,X,Z in (('画像特徴',B,rB),('エンコーダ出力',H,rH),('両腕の関節だけ',S[:,AJ],rs[:,AJ]),('左手だけ（関節+触覚）',S[:,LF],rs[:,LF])): f=fit(X); D[n]=f(Z); T[n]=f(X[~tr])
T=pd.DataFrame(T); D.to_csv(OV/'out/read.csv',index=False,float_format='%.4g')
def bs(d,f,n=1000):
    q=[x for _,x in d.groupby('run')]; m=[f(pd.concat([q[i] for i in rng.integers(0,len(q),len(q))])) for _ in range(n//2)]; return f'{f(d):+.2f} [{np.nanpercentile(m,2.5):+.2f},{np.nanpercentile(m,97.5):+.2f}]'
N=['画像特徴','エンコーダ出力','両腕の関節だけ','左手だけ（関節+触覚）']
for l,d in (('未学習教示',T),('実機1回目 把持',D[(D.kind=='1回目')&~D.miss]),('実機1回目 空振り',D[(D.kind=='1回目')&D.miss]),('実機 空振り後',D[D.kind=='空振り後'])):
    say(f'{l} 試行{d.run.nunique()} 場面{len(d)}')
    for n in N:
        s=f'  {n}: 誤差の中央値 {bs(d,lambda e:(e[n]-e.y).abs().median())} px, 偏り {bs(d,lambda e:(e[n]-e.y).mean())}, 相関 {bs(d,lambda e:np.corrcoef(e[n],e.y)[0,1])}'
        if n in N[:2]: s+=f' | 左手から推測した分を除いた残りの相関 {bs(d,lambda e:np.corrcoef(e[n]-e[N[3]],e.y-e[N[3]])[0,1])}'
        say(s)
        if n in N[:2] and 'pos' in d: say(f'     同じ靴下位置の中の相関 {bs(d,lambda e:np.corrcoef(e[n]-e.groupby("pos")[n].transform("mean"),e.y-e.groupby("pos").y.transform("mean"))[0,1])}')
# 画像の左の帯だけ / 中央だけを別位置のものに替えたときの読み取りの追従
fb,fe=fit(B),fit(H); held=F.index[F.ok.astype(bool)]; K=[];A=[];J=[]
for i,s in enumerate(SC):
    if s[0]!='1回目' or s[3]!=10: continue
    r,t=s[1],s[4]; ia=im(r,t)
    for d in rng.choice(held[(F.pos[held]-F.pos[r]).abs()>=2.5],3,replace=False):
        u=int(F.close[d])-10; o=op(d,u)
        if o is None: continue
        ib=im(d,u); a=op(r,t); xl=int(min(a[0],o[0]))-6; xr=int(max(a[2],o[2]))+6; C=ia.copy(); C[:,xl:xr]=ib[:,xl:xr]; L=ia.copy(); L[:,:xl]=ib[:,:xl]
        for n,v in (('開口と脚の帯',C),('左手側の帯',L)): K.append((r,d,n,o[3]-a[3],i)); A.append(st(r)[0][t]); J.append(v)
_,b1,h1=run_(A,J); K=pd.DataFrame(K,columns=['run','donor','n','w','i']); K['b']=fb(b1)-D['画像特徴'].to_numpy()[K.i]; K['e']=fe(h1)-D['エンコーダ出力'].to_numpy()[K.i]
for n,k in K.groupby('n',sort=False): say(f'読み取りの追従（入れ替え） {n}: 画像特徴 {bs(k,lambda e:(e.b*e.w).sum()/(e.w**2).sum())}, エンコーダ出力 {bs(k,lambda e:(e.e*e.w).sum()/(e.w**2).sum())}')
(OV/'out/read.txt').write_text('\n'.join(out)+'\n')
