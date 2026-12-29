"""README design: OOD per modality, one index and one threshold for the three failures -> out/result_p_ep.txt, out/events.csv"""
import sys; from pathlib import Path; OWN=Path(__file__).resolve().parent; R=OWN.parents[1]; sys.path[:0]=[str(R/'analysis/slip_diagnosis'),str(R/'analysis/real_1224/ensemble_cause')]
import numpy as np,pandas as pd; from common import pos
out=[]; say=lambda s='':(print(s),out.append(s)); rng=np.random.default_rng(0)
E=pd.read_csv(OWN/'out/events_raw.csv'); H=pd.read_csv(OWN/'out/holds.csv').set_index('run'); X={f.stem:dict(np.load(f)) for f in (OWN/'cache/score_p_ep').glob('*.npz')}
STALL=['eval_m4r2bin_m4r2_trial_5cm_09','eval_m4r2bin_m4r2_trial_10cm_01','eval_m4r2bin_m4r2_trial_15cm_07','eval_off16kbin_normal_10cm_02','eval_off16kbin_normal_12.5cm_02']; UNSURE=['eval_off16kbin_normal_5cm_02','eval_off16kbin_normal_15cm_05']
def plateau(r):
    S=np.load(OWN/f'cache/state_{r}.npy'); x=pos(S[:,:7],'L')[:,0]/2+pos(S[:,9:16],'R')[:,0]/2; s=int(H.s[r]); w=x[s:s+120]; return s+int(np.argmax(w>=w.max()-10))
ev=[]
for e in E.itertuples():
    if e.kind=='miss': ev.append((e.run,'miss '+e.side,e.t,e.end,e.outcome))
    elif e.sub=='mid' and e.other>=5000 and not e.run.endswith('5cm_03'): ev.append((e.run,'slip' if e.outcome!='dressed' else 'slip (dressed)',e.t,e.end,e.outcome))
for r in STALL+UNSURE: ev.append((r,'heel' if r in STALL else 'heel (unsure)',plateau(r),int(H.s[r]+H.held[r]),H.outcome[r]))
V=pd.DataFrame(ev,columns=['run','kind','t','end','outcome']); V.to_csv(OWN/'out/events.csv',index=False); say('events '+str(V.kind.value_counts().to_dict())+' | misses in runs of '+str(V[V.kind.str.startswith("miss")].run.nunique()))
sl=set(E[(E.kind=='slip')&(E['sub']=='mid')].run); N=H[(H.outcome=='dressed')&(H.L=='grasp')&(H.R=='grasp')&~H.index.isin(sl-{'eval_m4r2bin_m4r2_trial_5cm_03'})]; slow=N[N.held>200].index.tolist(); N=N[N.held<=200]; say(f'normal robot runs {len(N)}, dressed but held > 200 steps {len(slow)}')
SM=lambda v:np.convolve(v,np.ones(3)/3)[:len(v)]*np.r_[3.,1.5,np.ones(len(v)-2)]
def alarm(v,th):   # README rule; state per step
    a=np.zeros(len(v),bool); on=False; up=dn=0; v=SM(v)
    for t,x in enumerate(v):
        up=up+1 if x>th else 0; dn=dn+1 if x<=th else 0
        if not on and up>=3: on=True
        elif on and dn>=5: on=False
        a[t]=on
    return a
demo=[k for k in X if k.startswith('demo')]; CN=('picture','joints_L','joints_R','torque_L','torque_R','touch_L','touch_R'); IDX=['P','PX','PT','PU']; ALL=IDX+[f'{a}_{c}' for a in 'XT' for c in CN]
for x in X.values():
    x['time']=np.arange(len(x['S'])).astype(float)
G=lambda r,k:X['real__'+r][k]
first=lambda r:int(min([len(X['real__'+r]['S'])]+[c for c in [H.s[r]+H.held[r]]]))      # end of the hold
def rowmean(r,k,a,b): v=G(r,k)[a:b]; return np.median(v) if len(v)>=3 else np.nan
at=pd.read_csv(R/'analysis/real_1224/regrasp/attempts.csv'); at=at[at.n==1].set_index(['run','side']).close
def auc(p,n): p,n=np.array(p),np.array(n); p,n=p[np.isfinite(p)],n[np.isfinite(n)]; return (p[:,None]>n).mean()+.5*(p[:,None]==n).mean() if len(p) and len(n) else np.nan
def ci(p,n): p,n=np.array(p),np.array(n); b=[auc(rng.choice(p,len(p)),rng.choice(n,len(n))) for _ in range(400)]; return f'{auc(p,n):.2f} [{np.nanpercentile(b,2.5):.2f},{np.nanpercentile(b,97.5):.2f}]'
KIND={'miss R':['miss R'],'miss L':['miss L'],'slip':['slip','slip (dressed)'],'heel':['heel']}
WIN={'miss R':(3,13),'miss L':(3,13),'slip':(3,23),'heel':(60,140)}
def vals(k):
    o={}
    for n,ks in KIND.items():
        a,b=WIN[n]; p=[rowmean(e.run,k,int(e.t)+a,min(int(e.t)+b,int(e.end)) if n!='heel' else int(e.t)+b) for e in V[V.kind.isin(ks)].itertuples()]
        if n.startswith('miss'): q=[rowmean(r,k,int(at[r,n[-1]])+a,int(at[r,n[-1]])+b) for r in N.index]
        else: q=[rowmean(r,k,int(H.s[r])+30,int(H.s[r]+H.held[r])) for r in N.index]
        o[n]=(p,q)
    return o
say('\n1 separation from normal robot runs at the same stage: AUC (run level) | share of events above the 99 % point of unseen demos (all steps) / same share of the normal runs')
for k in ALL+['time']:
    th=np.quantile(np.concatenate([X[d][k] for d in demo]),.99); o=vals(k); say(f'{k:11s} '+' | '.join(f'{n}: {ci(p,q)} {np.nanmean(np.array(p)>th):.0%}/{np.nanmean(np.array(q)>th):.0%}' for n,(p,q) in o.items()))
def report(k,th,tag):
    r=[]
    for n,ks in list(KIND.items())+[('heel?',['heel (unsure)'])]:
        d=[];g=V[V.kind.isin(ks)]
        for e in g.itertuples():
            a=alarm(G(e.run,k),th); lim=min(int(e.end) if n!='heel' else 10**9,int(e.t)+(150 if n.startswith('heel') else 40),len(a)); i=np.flatnonzero(a[int(e.t):lim]); d.append((len(i)>0,i[0] if len(i) else np.nan,a[max(0,int(e.t)-1)]))
        d=np.array(d,float); r.append(f'{n} {int(d[:,0].sum())}/{len(d)} (delay {np.nanmedian(d[:,1]) if d[:,0].any() else np.nan:.0f}, already on {int(d[:,2].sum())})')
    fa=[alarm(G(x,k),th)[:int(H.s[x]+H.held[x])] for x in N.index]; fd=[alarm(X[x][k],th) for x in demo]
    say(f'{k:11s} {tag}: '+', '.join(r)+f' | false: normal robot runs {sum(a.any() for a in fa)}/{len(fa)} ({np.concatenate(fa).mean():.0%} of steps), demos {sum(a.any() for a in fd)}/{len(fd)}')
say('\n2 one threshold for all, set on unseen demos (90 % of their per-demo maxima): found within 40 steps (heel: 150 after the hands stopped advancing)')
TH={}
for k in IDX+['time']: TH[k]=np.quantile([SM(X[d][k]).max() for d in demo],.9); report(k,TH[k],'demo threshold')
say('\n3 NOT part of the design: threshold that gives <= 20 % false runs on the normal ROBOT runs (upper bound, uses robot data)')
for k in IDX+['time']+ALL[4:]:
    m=[SM(G(x,k))[:int(H.s[x]+H.held[x])] for x in N.index]; report(k,np.quantile([v.max() for v in m],.8),'robot threshold')
(OWN/'out/result_p_ep.txt').write_text('\n'.join(out)+'\n')
