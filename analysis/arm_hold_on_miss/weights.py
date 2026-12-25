"""④ only, plain ensemble with other weights k for ALL outputs (exp(-k i), i=0 oldest; k<0 = newest first), no gripper rule. Recorded frames of today's 40 runs (open loop).
close: first step the averaged width is < 25 mm vs the recorded close (search from close-45). open: starting closed at the recorded close, first step (>= 3 later) the average is > 35 mm while the hand is still closed in the recording (<= 60 steps).
usage: weights.py infer | score"""
from common import *
P=OUT/'dense_m4'; KS=[.01,0,-.02,-.05,-.1,-.2,-.5,-50]; C=closes()
if sys.argv[1]=='infer':
    import torch,time; torch.set_num_threads(4); P.mkdir(exist_ok=True)
    from regrasp_reach_eval import Planner, real_episodes
    pl=Planner(ROOT/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt','cpu')
    for r,g in C.groupby('run'):
        t0=time.time(); e=next(real_episodes(str(ONLINE/f'eval_{r}'),1)); need=np.zeros(len(e['S']),bool)
        for c in g.close: need[max(0,c-95):c+62]=True
        t=np.flatnonzero(need); o=np.concatenate([pl(list(e['S'][t[a:a+8]]),[e['img'](int(i)) for i in t[a:a+8]])[...,:18] for a in range(0,len(t),8)]).astype(np.float32); np.savez(P/f'{r}.npz',t=t,p=o); print(r,len(t),round(time.time()-t0),flush=True)
else:
    rows=[]; cache={}
    for r in C.itertuples():
        z=cache.setdefault(r.run,dict(np.load(P/f'{r.run}.npz'))); ix={int(t):i for i,t in enumerate(z['t'])}; w=W[r.side]; lim=min(60,int(r.held) if r.open>0 else r.T-r.close-1)
        for k in KS:
            def ens(t):
                q=[a for a in range(t-49,t+1) if a in ix]; h=np.exp(-k*(np.arange(len(q))-(len(q)-1 if k<0 else 0))); return h@np.array([z['p'][ix[a]][t-a,w] for a in q])/h.sum()
            cl=[t for t in range(max(r.close-45,0),r.close+16) if t in ix and ens(t)<.025]; op=[t-r.close for t in range(r.close+3,r.close+lim) if t in ix and ens(t)>.035]
            rows.append(dict(k=k,run=r.run,side=r.side,label=r.label,src=r.model,close=(cl[0]-r.close) if cl else 99,open=op[0] if op else -1,lim=lim))
    d=pd.DataFrame(rows); d.to_csv(OUT/'weights.csv',index=False)
    for lab,g in d.groupby('label'):
        print(lab,g[g.k==.01].shape[0]); print(g.groupby('k').apply(lambda x:pd.Series(dict(close_median=x.close.median(),closed_by_rec=(x.close<=0).mean(),never16=(x.close==99).sum(),opens=(x.open>=0).sum(),within10=((x.open>=0)&(x.open<=10)).sum(),within20=((x.open>=0)&(x.open<=20)).sum(),open_median=x.open[x.open>=0].median(),kept_after_10=((x.open<0)|(x.open>10)).sum()))).round(2).to_string())
    print(d[d.src=='m4'].groupby(['label','k']).apply(lambda x:pd.Series(dict(n=len(x),opens=(x.open>=0).sum(),within20=((x.open>=0)&(x.open<=20)).sum()))).unstack(0).to_string())
