"""Diagnosis after the failed gate (README): does the share of shifted samples explain the loss in unshifted accuracy? -> out/gate_ratio.txt"""
src=open(__file__.replace('gate_ratio','gate')).read().split('h1=[]')[0].replace('{1,3,5,10,20,30}','{1,3,5}'); exec(src)
L.clear(); u=np.flatnonzero(tr.m.sh.values==0); a=np.arange(len(tr.m)); half=np.r_[a,u,u]; H={}
for k0 in (0,3):
    for n,i,st in (('no shift',u,3000),('3:1',a,3000),('1:1',half,3000),('1:1 long',half,6000),('no shift long',u,6000)): H[n,k0]=[fit(tr,k,idx=i,n=st) for k in range(k0,k0+3)]
def base(hs): v=va.m.copy(); v[['px','py']]=pred(hs,va); v=v[(v.kind=='base')&(v.lead<=5)]; return v.assign(e=np.hypot(v.px-v.tx,v.py-v.ty))
def resp(z,hs):
    m=z.m.copy(); m[['px','py']]=pred(hs,z); b=m[m.kind=='base'].set_index(['ep','side','lead'])[['px','py']]; k=m.set_index(['ep','side','lead']).index; m['rx']=(m.px.values-b.loc[k].px.values)/m.dx.replace(0,np.nan); m['ry']=(m.py.values-b.loc[k].py.values)/m.dy.replace(0,np.nan); return m[m.lead<=5]
for (n,k0),hs in H.items():
    e=base(hs); r0_=base(H['no shift',0 if (n,k0)==('no shift',3) else k0]); d=e.assign(z=e.e-r0_.e); m=resp(va,hs); o=[]
    for s in 'LR': q=m[m.side==s]; o.append(f'{s} error {e[e.side==s].e.median():.2f}, minus no shift median {S3(boot(d[d.side==s],"z","ep"))} mean {S3(boot(d[d.side==s],"z","ep",np.mean))}; slopes <=12: rigid x {q[(q.kind=="rigid")&q.dx.abs().between(1,12)].rx.median():.3f} swing x {q[(q.kind=="swing")&(q.dx.abs()<=12)].rx.median():.3f} y {q[q.dy.abs()==12].ry.median():.3f}')
    pr(f'{n} seeds {k0}-{k0+2}: '+' | '.join(o))
(OUT/'gate_ratio.txt').write_text('\n'.join(L))
