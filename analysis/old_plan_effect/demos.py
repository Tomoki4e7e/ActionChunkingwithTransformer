"""(iv) averaged command v newest plan against what the person did, 40 demos the model never saw: re-closes (after any opening) and first closes -> out/demos.txt"""
import sys; from pathlib import Path
OWN=Path(__file__).resolve().parent; R0=OWN.parents[1]; sys.path[:0]=[str(R0/'src'),str(R0/'analysis/real_1224/ensemble_cause')]
from common import *; import replay
at=pd.read_csv(R0/'analysis/real_1224/regrasp/attempts.csv'); at=at[at.src.isin(['demo_test','demo_eval'])]; rows=[]
for (r,s),g in at.groupby(['run','side']):
    f=R0/f'analysis/common_anomaly/cache/plans/{r}.npz'
    if not f.is_file(): print('missing',r); continue
    z=np.load(f); C=z['C'].astype(float); S=z['S']; w=7 if s=='L' else 16; a=slice(0,7) if s=='L' else RA; replay.RW=w; W,_=replay.weights(C,S[:,w]); X=pos(C[...,a],s); H=pos(S[:,a],s); q=[(int(x),int(y),l) for x,y,l in zip(g.sort_values('n').close,g.sort_values('n').open,g.sort_values('n').label)]
    for n,(c,o,l) in enumerate(q):
        s0=0 if n==0 else q[n-1][1]
        for t in range(max(s0,c-40),c+1):
            k=np.flatnonzero(W[t]); cmd=W[t,k]@X[t-k,k]; k5=np.arange(min(5,t+1)); u=min(t+1,len(H)-1)
            rows.append(dict(run=r,side=s,n=n+1,label=l,prev=q[n-1][2] if n else 'first',to=t-c,wpre=W[t,k][(t-k)<s0].sum(),**{f'{nm}_now':np.linalg.norm(v-H[u]) for nm,v in (('cmd',cmd),('new',X[t,0]),('n5',X[t-k5,k5].mean(0)),('hold',H[t]))},**{f'{nm}_goal':np.linalg.norm(v-H[c]) for nm,v in (('cmd',cmd),('new',X[t,0]),('n5',X[t-k5,k5].mean(0)),('hold',H[t]))}))
D=pd.DataFrame(rows); D.to_csv(OWN/'out/demos.csv',index=False,float_format='%.4g'); out=[]
def b(d,k):
    x=d.groupby(['run','side','n'])[k].mean().reset_index(); g=[y[k].to_numpy() for _,y in x.groupby('run')]; m=[np.concatenate([g[i] for i in rng.integers(0,len(g),len(g))]).mean() for _ in range(2000)]; return f'{x[k].mean():+.1f} [{np.percentile(m,2.5):+.1f},{np.percentile(m,97.5):+.1f}]'
D['d_now']=D.cmd_now-D.new_now; D['d5_now']=D.cmd_now-D.n5_now; D['d_goal']=D.cmd_goal-D.new_goal; D['d5_goal']=D.cmd_goal-D.n5_goal
for nm,m in (('first closes',D.n==1),('re-closes after an EMPTY close',D.prev.isin(['empty','none'])),('re-closes after any opening',D.n>1)):
    for a,e in ((-40,-1),(-3,0)):
        d=D[m&(D.to>=a)&(D.to<=e)]; k=d.groupby(['run','side','n']).ngroups
        out.append(f'{nm}, steps {a}..{e} (n {k}, demos {d.run.nunique()}): distance to the person\'s hand: command {b(d,"cmd_now")}, newest {b(d,"new_now")}, last 5 {b(d,"n5_now")}, standing still {b(d,"hold_now")} | command - newest {b(d,"d_now")}, - last 5 {b(d,"d5_now")} || to the place of that close: command - newest {b(d,"d_goal")}, - last 5 {b(d,"d5_goal")}')
print('\n'.join(out)); (OWN/'out/demos.txt').write_text('\n'.join(out)+'\n')
