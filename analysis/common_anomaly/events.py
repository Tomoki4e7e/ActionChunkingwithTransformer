"""events -> out/events.csv, candidates for heel stalls (both hands hold long) -> stdout"""
import sys; from pathlib import Path; OWN=Path(__file__).resolve().parent; R=OWN.parents[1]; sys.path[:0]=[str(R/'analysis/slip_diagnosis'),str(R/'analysis/real_1224/ensemble_cause')]
import numpy as np,pandas as pd,detect; detect.PATTERN=dict(detect.PATTERN); from detect import contact; from common import pos
d=pd.read_csv(OWN/'runs.csv'); d=d[d.binary==True]; at=pd.read_csv(R/'analysis/real_1224/regrasp/attempts.csv'); sl=pd.read_csv(OWN/'out/slips.csv'); rows=[]; long=[]
for r in d.itertuples():
    S=np.load(OWN/f'cache/state_{r.run}.npy'); T=len(S); c={s:contact(S,s)[0] for s in 'LR'}; cl={'L':S[:,7]<.025,'R':S[:,16]<.025}; both=cl['L']&cl['R']&(c['L']>1500)&(c['R']>1500); a=b=0; best=(0,0)
    for t in range(T+1):
        if t<T and both[t]: b=t+1
        else:
            if b-a>best[1]-best[0]: best=(a,b)
            a=b=t+1
    x=pos(S[:,:7],'L')[:,0]/2+pos(S[:,9:16],'R')[:,0]/2; z=pos(S[:,:7],'L')[:,2]/2+pos(S[:,9:16],'R')[:,2]/2; s,e=best; g=at[at.run==r.run]
    f={h:g[(g.side==h)&(g.n==1)] for h in 'LR'}; lab={h:(f[h].label.iloc[0],int(f[h].close.iloc[0]),int(f[h].open.iloc[0])) if len(f[h]) else ('',-1,-1) for h in 'LR'}
    long.append(dict(run=r.run,outcome=r.outcome,T=T,s=s,held=e-s,lift=(z[s:e].max()-z[s]) if e>s else 0,adv=(x[s:e].max()-x[s]) if e>s else 0,L=lab['L'][0],R=lab['R'][0]))
    for h in 'LR':
        if lab[h][0] in ('empty','none'): rows.append(dict(run=r.run,kind='miss',side=h,t=lab[h][1],end=lab[h][2],outcome=r.outcome,sub=lab[h][0],T=T))
    for q in sl[sl.run==r.run].itertuples():
        o='R' if q.side=='L' else 'L'; w=np.median(c[o][max(0,q.onset-20):q.onset-5]); rows.append(dict(run=r.run,kind='slip',side=q.side,t=q.onset,end=q.onset+q.closed_after,outcome=r.outcome,sub='mid' if q.closed_after>=40 else 'short',other=w,before=q.before,T=T))
L=pd.DataFrame(long); L.to_csv(OWN/'out/holds.csv',index=False,float_format='%.4g'); E=pd.DataFrame(rows); E.to_csv(OWN/'out/events_raw.csv',index=False,float_format='%.5g')
print(len(d),'binary runs'); print(E[E.kind=='miss'].groupby(['side','sub']).size()); print(E[(E.kind=='slip')&(E['sub']=='mid')].drop(columns='T').to_string()); q=L[L.outcome=='dressed']; print('dressed held',q.held.describe().round(0).to_dict(),'lift',q.lift.describe().round(0).to_dict()); print(L[(L.held>200)|((L.held>100)&(L.outcome!='dressed'))].sort_values('held').to_string())
