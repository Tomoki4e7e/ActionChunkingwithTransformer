"""s_L, s_R の時系列 -> out/trace_<種類>.csv"""
from b import *
who=sys.argv[1]; rows=[]
for r,x in T[T.dom==who].iterrows():
    ts=[t for t in range(x.t0+2,x.close+1,3)]; ts=[x.close-k for k in range(0,min(x.close-x.t0-2,75),3)][::-1]; ts=sorted(set(ts)|{x.t0+5}); S_=[];I_=[]
    for t in ts:
        a,i=state(r)[t],image(r,t); S_.append(a);I_.append(i)
        for v in REF[x.pos]: s=a.copy(); s[LT]=v; S_.append(s);I_.append(i)
    l,q=[v.reshape(len(ts),6) for v in ends(raw(S_,I_))]; P=pos(state(r)[ts][:,:7],'L')
    for k,t in enumerate(ts): rows.append((r,t,t-x.t0,x.close-t,P[k,0],P[k,1],P[k,2],l[k,0],l[k,1:].mean(),q[k,0],q[k,1:].mean()))
pd.DataFrame(rows,columns=['r','t','a','l','L','Ly','Lz','pl','pl0','pr','pr0']).to_csv(LC/f'out/trace_{who}.csv',index=False,float_format='%.6g'); print('done',who,len(rows))
