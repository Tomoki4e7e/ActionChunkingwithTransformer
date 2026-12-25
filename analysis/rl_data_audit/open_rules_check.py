"""Where the wrong openings of the rules lie (k = steps since the close, left = steps to the end of the hold). Added after seeing the first tables."""
from open_rules_eval import *
print('\n\n==== CHECK (added afterwards)')
for nm,g in (('natural',n),('demos',dm)):
    f=g[g.label=='firm']
    for r in ('a','b','c','d0.3_3'):
        w=f[wrong(f,r)]; k=w[r]-w.close; q=w.H-w[r]; print(f'{nm:8s} {r:7s} wrong {len(w)}: k<=8 {(k<=8).sum()}, k 9-60 {((k>8)&(k<=60)).sum()}, k>60 {(k>60).sum()} | left 21-40 {(q<=40).sum()}, >40 {(q>40).sum()} | end {w.end.value_counts().to_dict()}')
# lag-free variant: decisions at k <= 8 can be the older plans that have not closed yet; J with the wrong openings at k > 8 only (misses unchanged, first decision only)
for r in ('a','b','c','dcv'): f=n[n.label=='firm']; w=wrong(f,r)&(f[r]-f.close>8); m=n[(n.label=='miss')&(n.n==1)]; print(r,'firm wrong at k>8',rate(w.sum(),len(f)),'J',round(ok(m,r).mean()-w.mean(),3))
b=boot(n,['b','c']); q=b[:,1]-b[:,0]; print('J(c)-J(b)',q[0].round(3),np.percentile(q[1:],[2.5,97.5]).round(3))
