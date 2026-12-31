"""2 模擬: 左の触覚を4通りにして両腕の関節だけを④の指令で進める -> out/sim_<種類>.csv"""
from b import *
who=sys.argv[1]; Q=T[T.dom==who]; rs=list(Q.index); rng=np.random.default_rng(5); CO=('記録','直後で固定','基準','別試行の直後'); KS={}
for r in rs:
    o=[d for d in rs if d!=r and Q.pos[d]==Q.pos[r]]; d=rng.choice(o); c=state(r)[Q.t0[r]+5][LT]; KS[r]=(None,c,np.mean(REF[Q.pos[r]],0),state(d)[Q.t0[d]+5][LT],d)
n={r:min(Q.close[r]-Q.t0[r]-5,60) for r in rs}; W=np.exp(-.01*np.arange(60)); cur={};buf={};rows=[]
for i in range(max(n.values())):
    K=[(r,c) for r in rs if i<n[r] for c in range(4)]; S_=[];I_=[]
    for r,c in K:
        t=Q.t0[r]+5+i; s=state(r)[t].copy()
        if i: s[:7],s[RA]=cur[r,c]
        if c: s[LT]=KS[r][c]
        S_.append(s); I_.append(image(r,t))
    for k,q in zip(K,raw(S_,I_)):
        b=buf.setdefault(k,[]); b.append(q); js=range(max(0,i-49),i+1); v=np.array([b[j][i-j] for j in js]); w=W[:len(v)]; m=(v*w[:,None]).sum(0)/w.sum(); cur[k]=(m[:7],m[RA])
        if i==n[k[0]]-1: j=np.flatnonzero(q[:,16]<.025); rows.append((k[0],CO[k[1]],KS[k[0]][4],pos(m[:7][None],'L')[0][0],pos(q[j[0] if len(j) else 49,RA][None])[0][0]))
D=pd.DataFrame(rows,columns=['r','c','donor','Lend','R']); D['L0']=[pos(state(r)[Q.t0[r]+5][None,:7],'L')[0][0] for r in D.r]; D['D']=D.Lend-D.L0; D['Dreal']=[pos(state(r)[Q.t0[r]+5+n[r]-1][None,:7],'L')[0][0]-l for r,l in zip(D.r,D.L0)]; D.to_csv(LC/f'out/sim_{who}.csv',index=False,float_format='%.6g'); print('done',who)
