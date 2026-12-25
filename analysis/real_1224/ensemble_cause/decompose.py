from common import *
RU=runs(); assert np.abs(pos(np.load(ME/'out'/f'{list(RU)[0]}.npz')['S'][:5,RA])-1000*fk.point('R',np.load(ME/'out'/f'{list(RU)[0]}.npz')['S'][:5,RA])).max()<1e-6
AG=[(0,5),(5,10),(10,20),(20,30),(30,40),(40,50)]; PH=['before 1st close','closed empty','open after miss']; out=[]; cyc=[]; rec=[]; own=[]; lin=[]
for r,i in RU.items():
    z=np.load(ME/f'out/{r}.npz'); C,W,S=z['C'],z['W'],z['S']; T=len(S); m=pos(S[:,RA])[:,0]; X=pos(C[...,RA])[...,0]; cmd=pos(z['cmd'])[:,0]; t0,t1=i['t0'],i['t1']; m0=m[t0]
    ph=np.full(T,2); ph[:t0]=0
    for a,b,_ in i['closes']: ph[a:min(b,T)]=1
    q=i['closes']
    for n,(a,b,l) in enumerate(q):
        if n+1<len(q):
            c=q[n+1][0]; cyc.append(dict(run=r,group=i['group'],n=n+1,closed=m[b]-m[a],open=m[c]-m[b],tc=b-a,to=c-b,last=n+2==len(q)))
    for t in range(t0+1,t1+1):
        g=np.flatnonzero(W[t]); w=W[t,g]; x=X[t-g,g]; lin.append(w@x-cmd[t]); o=dict(run=r,group=i['group'],t=t,phase=PH[ph[t]],lead=cmd[t]-m[t],isclose=any(t==c[0] for c in q),dm=m[t]-m0,dc=cmd[t]-m0,dstep=m[t]-m[t-1])
        for a,b in AG: s=(g>=a)&(g<b); o[f'L{a}']=w[s]@(x[s]-m[t]); o[f'D{a}']=w[s]@(x[s]-m0); o[f'W{a}']=w[s].sum(); o[f'G{a}']=(x[s].mean()-m0) if s.any() else np.nan
        for k in range(3): s=ph[t-g]==k; o[f'pL{k}']=w[s]@(x[s]-m[t]); o[f'pD{k}']=w[s]@(x[s]-m0); o[f'pW{k}']=w[s].sum()
        rec.append(o)
        d=X[t]-X[t,0]; w16=C[t,:,16]; j=np.flatnonzero(w16<.025); j=j[0] if len(j) else -1
        own.append(dict(run=r,group=i['group'],phase=PH[ph[t]],since=0,start=X[t,0]-m[t],d10=d[10],d25=d[25],d49=d[49],close_at=j,closex=X[t,j]-m0 if j>=0 else np.nan,closerel=X[t,j]-m[t] if j>=0 else np.nan))
rec,cyc,own=map(pd.DataFrame,(rec,cyc,own)); rec.to_csv(ME/'out/steps.csv',index=False,float_format='%.4g'); cyc.to_csv(ME/'out/cycles.csv',index=False,float_format='%.4g'); own.to_csv(ME/'out/own.csv',index=False,float_format='%.4g')
o=[f'averaging positions instead of joints: max {np.abs(lin).max():.2f} mm']
for G in ('failed','regrasped'):
    c=cyc[cyc.group==G]; s=c.groupby('run')[['closed','open']].sum(); tc=c.groupby('run')[['tc','to']].median(); e=rec[(rec.group==G)&rec.isclose].groupby('run'); last=e.dm.last()
    o.append(f'\n== {G}: {len(last)} runs with a re-close, cycles {len(c)} | drift at the last close {ci(last)}, median {last.median():.0f} mm; summed over cycles: while closed {ci(s.closed)}, while open {ci(s.open)}; per cycle closed {ci(c.groupby("run").closed.mean())} ({tc.tc.median():.0f} steps), open {ci(c.groupby("run").open.mean())} ({tc.to.median():.0f} steps)')
    f=c[c.n==1]; o.append(f'  first cycle only: closed {ci(f.closed)}, open {ci(f.open)}; later cycles (run means): closed {ci(c[c.n>1].groupby("run").closed.mean())}, open {ci(c[c.n>1].groupby("run").open.mean())}')
    x=rec[(rec.group==G)&rec.isclose].groupby('run').mean(numeric_only=True); o.append('  command minus first-miss position at the re-closes (mean of runs): '+ci(x.dc)); 
    o.append('   by age  : '+'; '.join(f'{a}-{b-1}: {x[f"D{a}"].mean():+.1f} mm (weight {x[f"W{a}"].mean():.2f}, target of the group {x[f"G{a}"].mean():+.1f})' for a,b in AG)); o.append('   by phase: '+'; '.join(f'{PH[k]}: {x[f"pD{k}"].mean():+.1f} mm (weight {x[f"pW{k}"].mean():.2f}, group target {(x[f"pD{k}"]/x[f"pW{k}"].where(x[f"pW{k}"]>.02)).mean():+.1f})' for k in range(3)))
    for P in PH[1:]:
        y=rec[(rec.group==G)&(rec.phase==P)].groupby('run').mean(numeric_only=True); o.append(f'  steps "{P}": hand moves {y.dstep.mean():+.2f} mm/step; command minus hand {ci(y.lead)} = by age '+', '.join(f'{a}-{b-1}: {y[f"L{a}"].mean():+.1f}(w{y[f"W{a}"].mean():.2f})' for a,b in AG)+' | by phase '+', '.join(f'{PH[k]}: {y[f"pL{k}"].mean():+.1f}(w{y[f"pW{k}"].mean():.2f})' for k in range(3)))
        v=own[(own.group==G)&(own.phase==P)].groupby('run').mean(numeric_only=True); o.append(f'   plans made then: start minus hand {ci(v.start)}; moves within the plan after 10 / 25 / 49 steps {ci(v.d10)} / {ci(v.d25)} / {ci(v.d49)}; own next close {ci(v.closerel)} from the hand, {ci(v.closex)} from the first miss')
t='\n'.join(o); print(t); (ME/'out/decompose.txt').write_text(t+'\n')
