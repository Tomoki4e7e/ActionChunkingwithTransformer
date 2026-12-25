"""Test 3 / 4: arm_hold_on_miss/stall.py scheme on the GPU (same response, same nearest-demo-frame images) with all rules at once, all unseen TEST demos with both closes. Ranking only. -> out_v2/lagsim.csv, out_v2/lagsim_picks.csv"""
from live_v2 import *
import torch,time; from regrasp_reach_eval import Planner,demo_episodes
import rollout as ro
guard(); pl=Planner(CK,'cuda'); keep=[]; pl.model.model.transformer.encoder.register_forward_hook(lambda m,i,o:keep.append(torch.stack([o[3:].mean(0),o[1],o[2]],1).float().cpu().numpy())); A=ARMS; p=np.load(R/'analysis/arm_hold_on_miss/out/dyn.npz')['p']; rms=lambda v:np.rad2deg(np.sqrt((v**2).mean(-1)))
M=Models(); rules=['ref']+testset(); R_=[]
for e in demo_episodes(DATA,'test'):
    S=e['S']; cl=[np.flatnonzero(S[:,w]<.025) for w in (7,16)]
    if not all(len(c) for c in cl): continue
    first=min(c[0] for c in cl); both=max(c[0] for c in cl)+10
    for sc,a,b,N in (('approach',0,int(first),2*int(first)+60),('pull',int(both),int(min(both+80,len(S)-1)),220)):
        if b-a<20: continue
        for q in rules: R_.append(dict(e=e,sc=sc,a=a,b=b,N=min(N,320),q=q,s=a,x=S[a,A].astype(float),v=np.zeros(14),X=[],C=[],F=[],pol=ro.make_policy(1.,10) if q=='ref' else None))
print(len(R_),'rollouts',len({r['e']['name'] for r in R_}),'demos',flush=True); t0=time.time()
bank=Bank(M,['avg' if r['q']=='ref' else r['q'] for r in R_],[0]*len(R_),np.stack([r['e']['S'][:5].mean(0) for r in R_]),[r['e'].setdefault('past',{}).setdefault(r['a'],r['e']['S'][:max(r['a'],1)]) for r in R_])
for k in range(320):
    act=[n for n,r in enumerate(R_) if k<r['N'] and not r.get('done')]
    if not act: break
    if k%20==0: guard()
    Z=np.stack([R_[n]['e']['S'][R_[n]['s']] for n in act]).astype(np.float64); Z[:,A]=np.stack([R_[n]['x'] for n in act]); P=[]; keep.clear(); im={}
    img=[im.setdefault((R_[n]['e']['name'],R_[n]['s']),R_[n]['e']['img'](int(R_[n]['s']))) for n in act]
    for a in range(0,len(act),256): P.append(pl(list(Z[a:a+256].astype(np.float32)),img[a:a+256])[...,:18])
    P=np.concatenate(P); cmd,_=bank.step(np.array(act),Z,np.concatenate(keep),P)
    for j,n in enumerate(act):
        r=R_[n]; c=(ro.step(r['pol'],P[j],Z[j]) if r['q']=='ref' else cmd[j])[A]; d=p[:,0]*(c-r['x'])+p[:,1]*r['v']+p[:,2]; r['x']=r['x']+d; r['v']=d; r['X'].append(r['x'].copy()); r['C'].append(c)
        S=r['e']['S']; lo,hi=max(r['a'],r['s']-3),min(len(S)-1,r['s']+40); r['s']=lo+int(np.argmin(((S[lo:hi+1][:,A]-r['x'])**2).sum(1))); r['F'].append(r['s'])
        if r['s']>=r['b']+15: r['done']=True
    if k%40==0: print(k,len(act),round(time.time()-t0),flush=True)
rows=[]
for n,r in enumerate(R_):
    S=r['e']['S']; X=np.array(r['X']); F=np.array(r['F']); C=np.array(r['C']); m=r['b']-r['a']; hit=np.flatnonzero(F>=r['b']-5); end=len(X) if not len(hit) else hit[0]+1; j=np.rad2deg(np.abs(np.diff(C[:end],axis=0)).max(1)) if end>1 else np.zeros(1); pk=np.bincount(bank.pick[n][:end],minlength=6)/end
    rows.append(dict(ep=r['e']['name'],sc=r['sc'],rule=r['q'],reached=len(hit)>0,frac=(F.max()-r['a'])/m,time_ratio=(hit[0]+1)/(m-5) if len(hit) else np.nan,start=rms(S[r['b'],A]-S[r['a'],A]),best=rms(X-S[r['b'],A]).min(),jump=j.max(),j95=np.quantile(j,.95),**dict(zip(NAMES,pk))))
d=pd.DataFrame(rows); d.to_csv(OUT2/'lagsim.csv',index=False,float_format='%.4g'); print(round(time.time()-t0),'s'); g=d.groupby(['rule','sc']).agg(n=('ep','size'),reached=('reached','sum'),frac=('frac','mean'),jump=('jump','max'),jump_med=('jump','median'),j95=('j95','median'),**{k:(k,'mean') for k in NAMES}).unstack('sc')
print(d.groupby(['rule','sc']).agg(n=('ep','size'),reached=('reached','sum'),frac=('frac','mean'),best=('best','median'),jump_med=('jump','median'),jump_max=('jump','max'),j95=('j95','median'),**{k:(k,'mean') for k in NAMES}).round(2).to_string())
