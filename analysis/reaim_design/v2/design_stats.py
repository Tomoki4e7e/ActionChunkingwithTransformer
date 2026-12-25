"""Numbers for the design of the near-closing shift -> out/design_stats.txt"""
from lib import *
L=[]
def pr(x): print(x); L.append(str(x))
V={s:[] for s in 'LR'}; Q={s:[] for s in 'LR'}; ON={s:[] for s in 'LR'}; TC={s:{} for s in 'LR'}; CP={s:[] for s in 'LR'}; AP={s:[] for s in 'LR'}; MV={s:[] for s in 'LR'}
for e in episodes('train'):
    S=e['S'].astype(float)
    for s in 'LR':
        w=S[:,W[s]]; c=np.flatnonzero((w[1:]<.035)&(w[:-1]>=.035))+1
        if not len(c): continue
        k=c[0]; h=px(s,S); v=np.linalg.norm(np.diff(h,axis=0),axis=1); a=max(k-60,0); V[s]+=list(v[a:k-5]); Q[s]+=list(np.rad2deg(np.sqrt((np.diff(S[:,ARM[s]],axis=0)**2).mean(1)))[a:k-5])
        MV[s]+=[np.linalg.norm(h[t+10]-h[t])/10 for t in range(a,max(k-10,a))]
        o=k
        while o>0 and w[o-1]-w[o]>.0005: o-=1
        ON[s].append((k-o,w[o],int(np.argmax(w[k:]<.025)))); T=np.abs(S[:,TAC[s]]-S[:5,TAC[s]].mean(0)).sum(1); base=T[5:max(k-40,6)].std()+T[5:max(k-40,6)].mean()
        for l in (0,1,2,3,5,8,12,20): TC[s].setdefault(l,[]).append(T[k-l]/base if k-l>=0 else np.nan)
        CP[s].append(S[k,ARM[s]]); AP[s].append(S[max(k-90,0):k+1,ARM[s]])
for s in 'LR':
    pr(f'{s} free hand speed px/step, last 60 steps before the close: '+' '.join(f'p{p} {np.percentile(V[s],p):.2f}' for p in (25,50,75,90,95,99))+' | mean over 10 steps '+' '.join(f'p{p} {np.percentile(MV[s],p):.2f}' for p in (50,75,90,95,99))+' | joint deg/step '+' '.join(f'p{p} {np.percentile(Q[s],p):.2f}' for p in (50,90,95,99)))
    o=np.array(ON[s]); pr(f'   closing motion: onset to 35 mm steps median {np.median(o[:,0])} p90 {np.percentile(o[:,0],90)}, 35 to 25 mm {np.median(o[:,2])}; width at onset {np.median(o[:,1])*1e3:.0f} mm'); pr('   touch / own no-contact level by lead: '+' '.join(f'{l}:{np.nanmedian(v):.2f} (p90 {np.nanpercentile(v,90):.2f})' for l,v in TC[s].items()))
    P=np.array(CP[s]); A=np.concatenate(AP[s]); C0=np.rad2deg(1); pr(f'   closing position spread px sd {px_sd if (px_sd:=(P@J[s].T).std(0).round(1).tolist()) else ""}')
    for d in ((6,0),(12,0),(20,0),(-20,0),(0,23),(0,-23),(20,23)):
        dq=K[s]@np.array(d,float); n=[np.rad2deg(np.sqrt(((A-(p+dq))**2).mean(1).min())) for p in P]; n2=[np.rad2deg(np.sqrt(((np.delete(P,i,0)-(p+dq))**2).mean(1).min())) for i,p in enumerate(P)]; lo,hi=A.min(0),A.max(0); out=np.mean([np.any((p+dq<lo-.035)|(p+dq>hi+.035)) for p in P]); pr(f'   shift {d}: joint change rms {np.rad2deg(np.sqrt((dq**2).mean())):.1f} max {np.rad2deg(np.abs(dq).max()):.1f} deg; nearest demonstrated approach pose rms {np.median(n):.1f} deg, nearest closing pose {np.median(n2):.1f}; outside the demonstrated joint range {out:.0%}')
(OUT/'design_stats.txt').write_text('\n'.join(L))
