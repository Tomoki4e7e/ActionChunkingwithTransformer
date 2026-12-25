"""D: upper limit of any selector over ④'s cached plans (ages 0..49 for the current time). Open loop on recorded frames. cache/*.npz + arm_hold_on_miss/out/dense_m4 -> out/oracle*.csv, printed tables.
chunk(q)[j] is the target for the state at q+j+1; candidate of age a at time t = chunk(t-a)[a] (target S[t+1])."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import sys; from pathlib import Path
R=Path(__file__).resolve().parents[2]; ME=Path(__file__).resolve().parent; sys.path.insert(0,str(ME))
from distance import *; from reach_set_eval import contact_label
OUT=ME/'out'; W={'L':7,'R':16}; TAC={'L':slice(126,216),'R':slice(36,126)}; PAT=np.load(R/'log/tactile_empty_pattern/both.npz'); AR=np.r_[0:7,9:16]; K=50
pd.set_option('display.width',240,'display.max_columns',40,'display.max_rows',200)
def obs(r): return pd.read_csv(R/f'output/online/{r}/inference.csv',usecols=[f'observed_{i}' for i in range(18)])[[f'observed_{i}' for i in range(18)]].to_numpy()
def full(t,p,T):
    P=np.full((T,K,18),np.nan,np.float32); P[t]=p; return P
def cands(P,t): a=np.arange(min(K,t+1)); return P[t-a,a]            # (ages,18), age 0 = newest
def closes_of(S,s):
    x=S[:,W[s]]<.025; C=S[:,TAC[s]].astype(float)-S[:5,TAC[s]].mean(0); o=[]
    for c in np.flatnonzero(x[1:]&~x[:-1])+1:
        n=np.flatnonzero(S[c:,W[s]]>.035); e=c+int(n[0]) if len(n) else len(S); a,b=min(c+8,e-1),min(c+23,e); o.append((int(c),int(e),contact_label(C[a:max(b,a+1)].mean(0),PAT[SD[s]+'_u'])))
    return o
def relose(p,s):      # first re-close after an opening inside one chunk -> step or None
    w=p[:,W[s]]; o=np.flatnonzero(w>.035)
    if not len(o): return None
    c=np.flatnonzero(w[o[0]:]<.025); return o[0]+c[0] if len(c) else None
# ---------- robot closes
c=pd.read_csv(OUT/'closes_all.csv'); l=pd.read_csv(OUT/'labels.csv').set_index('run'); D=pd.read_csv(OUT/'distance.csv').set_index(['run','side']); IDEAL={s:D[(D.label=='grasp')&~D.staged].xs(s,level='side')[['ox','oy']].median().values for s in 'LR'}
fix=(c.run=='eval_m13bin_normal_5cm_02')&(c.side=='R')&(c.n==1); c.loc[fix,'label']='grasp'
plans={}
for r in l.index:
    f=ME/f'cache/real__{r}.npz'; g=R/f'analysis/arm_hold_on_miss/out/dense_m4/{r[5:]}.npz'
    if f.is_file() or g.is_file(): z=np.load(f if f.is_file() else g); plans[r]=(z['t'],z['p'])
rows=[];steps=[];land=[]
for r in c[c.run.isin(plans)].itertuples():
    if r.label not in ('empty','none','grasp'): continue
    lab='grasp' if r.label=='grasp' else 'miss'; t,p=plans[r.run]; T=int(r.T); P=full(t,p,T); w=W[r.side]; has=np.isfinite(P[:,0,0]); S=obs(r.run); lim=min(60,r.held-1); src='m4' if 'eval_m4' in r.run else 'm13' if 'eval_m13' in r.run else 'other'
    ts=[u for u in range(r.close+3,r.close+lim) if has[max(0,u-49):u+1].all()]
    if len(ts)<5: continue
    o=dict(run=r.run,src=src,side=r.side,n=r.n,label=lab,held=r.held,steps=len(ts)); q=[]
    for u in ts:
        v=cands(P,u)[:,w]; k=u-r.close; a=np.flatnonzero(v>.035); q.append((k,len(a)>0,(a<=k-1).any() if len(a) else False,(a>k-1).any() if len(a) else False,(v>.035).mean(),(v[:max(k,1)]>.035).mean(),v[0]>.035,a.min() if len(a) else -1,a.max() if len(a) else -1,(v[:k]<.025).any()))
    q=pd.DataFrame(q,columns=['k','any','post','pre','frac','frac_post','newest','youngest','oldest','some_closed']); steps.append(q.assign(label=lab,src=src,run=r.run,side=r.side,n=r.n))
    for m in ('any','post','newest'):
        x=q.k[q[m]]; o[f'{m}_first']=x.min() if len(x) else -1; o[f'{m}_share']=q[m].mean()
    # landing of the re-closes planned after the close
    im=cv2.imread(str(R/f'output/online/{r.run}/inputs/{max(r.close-5,0):06d}.png')); e=opening(im)
    if e is not None and lab=='miss':
        e=np.array(e[:2] if r.side=='L' else e[2:]); ideal=e+IDEAL[r.side]; h0=px(r.side,S[r.close]); sg=1 if r.side=='L' else -1; o['err0']=np.hypot(*(h0-ideal)); q_=[u for u in range(r.close+3,r.close+max(lim,4)) if has[u]]
        for u in q_:
            j=relose(P[u],r.side)
            if j is None: continue
            h=px(r.side,P[u,j]); land.append(dict(run=r.run,side=r.side,n=r.n,src=src,k=u-r.close,j=j,dx=sg*(h[0]-h0[0]),dy=h[1]-h0[1],err=np.hypot(*(h-ideal)),err0=o['err0'],rms=np.rad2deg(np.sqrt(((P[u,j,ARM[r.side]]-S[r.close,ARM[r.side]])**2).mean()))))
    rows.append(o)
d=pd.DataFrame(rows); d.to_csv(OUT/'oracle_robot.csv',index=False,float_format='%.4g'); st=pd.concat(steps); st.to_csv(OUT/'oracle_steps.csv',index=False,float_format='%.3g'); L=pd.DataFrame(land); L.to_csv(OUT/'oracle_landing.csv',index=False,float_format='%.4g')
print('=== D1/D3 robot closes: an OPEN candidate (> 35 mm) for the current time while the hand stays closed (k = 3.. <= 60 after the close)')
d['first']=np.where(d.n==1,'first close','later'); 
def sm(g): return pd.Series(dict(closes=len(g),any=(g.any_first>=0).sum(),any10=((g.any_first>=0)&(g.any_first<=10)).sum(),any20=((g.any_first>=0)&(g.any_first<=20)).sum(),post=(g.post_first>=0).sum(),post10=((g.post_first>=0)&(g.post_first<=10)).sum(),post20=((g.post_first>=0)&(g.post_first<=20)).sum(),new10=((g.newest_first>=0)&(g.newest_first<=10)).sum(),new20=((g.newest_first>=0)&(g.newest_first<=20)).sum(),share_any=g.any_share.median(),share_post=g.post_share.median(),share_new=g.newest_share.median()))
print(d.groupby(['label','first','src']).apply(sm).round(2).to_string()); print(d.groupby(['label','first']).apply(sm).round(2).to_string())
g=st[st.n==1]; b=pd.cut(g.k,[2,5,10,20,30,60]); print(g.groupby(['label',b])[['any','post','pre','newest','frac','frac_post','youngest','oldest','some_closed']].mean().round(2).to_string())
u=g[g.k.between(5,20)].groupby(['run','side','label']).frac_post.mean().reset_index(); print('fraction of post-close plans saying open, k 5-20: AUC miss vs grasp',round(auc(u.label=='miss',u.frac_post),2),len(u))
print('=== landing of planned re-closes relative to the missed close (dx > 0 = inward for the image: L right, R left)')
if len(L):
    z=L.groupby(['run','side','n','src']).agg(plans=('dx','size'),dxmed=('dx','median'),dxlo=('dx','min'),dxhi=('dx','max'),dymed=('dy','median'),dylo=('dy','min'),dyhi=('dy','max'),err0=('err0','first'),best=('err','min'),med=('err','median'),rms=('rms','median')).reset_index(); z['better3']=z.best<z.err0-3; z['med_better3']=z.med<z.err0-3; z['first']=z.n==1
    z.to_csv(OUT/'oracle_landing_scene.csv',index=False,float_format='%.4g'); print('misses with an opening + some re-close plan',len(z),'of',(d.label=='miss').sum())
    for n,g in [('all',z),('first',z[z['first']]),('m4 runs',z[z.src=='m4']),('L',z[z.side=='L']),('R',z[z.side=='R'])]: print(f"{n:8s} n {len(g)} runs {g.run.nunique()} err0 {g.err0.median():.1f} median plan {g.med.median():.1f} BEST plan {g.best.median():.1f}; best >= 3 px nearer {g.better3.sum()}, median plan >= 3 px nearer {g.med_better3.sum()}; dx median {g.dxmed.median():.1f} [min {g.dxlo.median():.1f}, max {g.dxhi.median():.1f}] dy {g.dymed.median():.1f} [{g.dylo.median():.1f}, {g.dyhi.median():.1f}]; arm rms from the miss pose {g.rms.median():.1f} deg")
# ---------- unseen demos
rows=[];hold=[];reg=[]
for f in sorted((ME/'cache').glob('demo_*.npz')):
    z=np.load(f); S=z['S'].astype(float); P=full(z['t'],z['p'],len(S)); T=len(S); C={s:closes_of(S,s) for s in 'LR'}; cl={s:S[:,W[s]]<.025 for s in 'LR'}; near=np.zeros(T,bool); firstc=min([x[0][0] for x in C.values() if x] or [T])
    rg=any(a[2]!='grasp' for s in 'LR' for a in C[s][:-1])
    for s in 'LR':
        for a,b,_ in C[s]: near[max(0,a-5):a+16]=True
    both=cl['L']&cl['R']
    for t in range(49,T-11):
        v=cands(P,t); ph='closing' if near[t] else 'two-hand' if both[t] else 'approach' if t<firstc else 'one-hand' if (cl['L']|cl['R'])[t] else 'open after'
        y=S[t+1,AR]; E=np.rad2deg(np.abs(v[:,AR]-y)).mean(1); w=np.exp(-.01*np.arange(len(v)))[::-1]; ens=w@v/w.sum(); H=10; fa=np.arange(0,40); seg=np.stack([P[t-a,a:a+H][:,AR] for a in fa]); Y=S[t+1:t+1+H,AR]; EH=np.rad2deg(np.abs(seg-Y)).mean((1,2)); ensH=np.stack([ (lambda q:(np.exp(-.01*np.arange(len(q)))[::-1]@q)/np.exp(-.01*np.arange(len(q))).sum())(np.stack([P[t-a,a+j] for a in range(0,K-j)])) for j in range(H)])[:,AR]
        sp=np.rad2deg(v[:,AR]); d_=Y[-1]-S[t,AR]; n=np.linalg.norm(d_); prog=lambda q:((q-S[t,AR])@d_)/n**2 if n>np.deg2rad(1)*np.sqrt(14) else np.nan
        bh=EH.argmin(); rows.append(dict(ep=f.stem,rg=rg,t=t,phase=ph,oracle=E.min(),newest=E[0],oldest=E[-1],ens=np.rad2deg(np.abs(ens[AR]-y)).mean(),random=E.mean(),hold=np.rad2deg(np.abs(S[t,AR]-y)).mean(),age=int(E.argmin()),std=sp.std(0).mean(),rng=np.ptp(sp,0).mean(),
            H_oracle=EH.min(),H_newest=EH[0],H_old=EH[-1],H_ens=np.rad2deg(np.abs(ensH-Y)).mean(),H_random=EH.mean(),H_hold=np.rad2deg(np.abs(S[t,AR]-Y)).mean(),H_age=int(bh),p_oracle=prog(seg[bh,-1]),p_newest=prog(seg[0,-1]),p_ens=prog(ensH[-1])))
    for s in 'LR':
        for i,(a,b,lab) in enumerate(C[s]):
            if lab=='grasp' and b-a>20:
                ts=[t for t in range(max(a+3,49),b)]; q=np.array([[ (cands(P,t)[:t-a,W[s]]>.035).any(), cands(P,t)[0,W[s]]>.035,(cands(P,t)[:t-a,W[s]]>.035).mean()] for t in ts]); left=b-np.array(ts); hold+= [dict(ep=f.stem,side=s,close=a,opens=b<T,left=x,k=t-a,any=y[0],newest=y[1],frac=y[2]) for t,x,y in zip(ts,left,q)]
            if lab!='grasp' and i+1<len(C[s]):
                n=C[s][i+1]; h0=px(s,S[a]); h1=px(s,S[n[0]]); sg=1 if s=='L' else -1; B=[]
                for u in range(a+3,n[0]):
                    if S[u,W[s]]<.025: j=relose(P[u],s)
                    else: x=np.flatnonzero(P[u,:,W[s]]<.025); j=x[0] if len(x) else None
                    if j is not None: h=px(s,P[u,j]); B.append((np.hypot(*(h-h1)),np.rad2deg(np.sqrt(((P[u,j,ARM[s]]-S[n[0],ARM[s]])**2).mean())),sg*(h[0]-h0[0]),u-a,u<b))
                if B:
                    B=np.array(B); cw=B[B[:,4]==1]; reg.append(dict(ep=f.stem[5:],side=s,label=lab,next=n[2],wait=n[0]-a,human_dx=sg*(h1-h0)[0],human_dy=(h1-h0)[1],human_px=np.hypot(*(h1-h0)),human_deg=np.rad2deg(np.sqrt(((S[n[0],ARM[s]]-S[a,ARM[s]])**2).mean())),plans=len(B),best_px=B[:,0].min(),med_px=np.median(B[:,0]),best_deg=B[:,1].min(),med_deg=np.median(B[:,1]),plan_dx_med=np.median(B[:,2]),closed_plans=len(cw),closed_best_deg=cw[:,1].min() if len(cw) else np.nan,closed_best_px=cw[:,0].min() if len(cw) else np.nan))
e=pd.DataFrame(rows); e.to_csv(OUT/'oracle_demos.csv',index=False,float_format='%.4g'); hd=pd.DataFrame(hold); hd.to_csv(OUT/'oracle_holds.csv',index=False,float_format='%.3g'); rr=pd.DataFrame(reg); rr.to_csv(OUT/'oracle_demo_regrasp.csv',index=False,float_format='%.4g')
print('\n=== D2 unseen demos',e.ep.nunique(),'steps',len(e),'(t >= 49, full 50 candidates); mean abs arm error, 14 joints, deg. 1 step ahead'); V=['oracle','ens','newest','oldest','random','hold','std','rng','age']; H_=['H_oracle','H_ens','H_newest','H_old','H_random','H_hold','H_age','p_oracle','p_ens','p_newest']
w=e.groupby(['phase','ep'])[V+H_].mean(); m=w.groupby('phase').mean(); m.insert(0,'n',e.groupby('phase').size()); m.insert(1,'eps',w.groupby('phase').size()); print('mean of episode means'); print(m[['n','eps']+V].round(2).to_string()); print('10-step segment of one plan (ages 0-39); p = progress along the true 10-step motion, 1 = as the demo'); print(m[H_].round(2).to_string()); a=e.groupby('ep')[V+H_].mean().mean(); print('ALL',a.round(2).to_dict())
print('oracle age share 0-4 / 5-19 / 20-49:',pd.cut(e.age,[-1,4,19,49]).value_counts(normalize=True,sort=False).round(2).tolist())
print('\n=== D3 demo holds (touch = grasp)',hd.groupby(['ep','side','close']).ngroups,'holds'); hd['z']=pd.cut(hd.left,[0,10,30,50,999],labels=['<=10 before opening','11-30','31-50','>50']); x=hd[hd.opens]; print(x.groupby('z')[['any','newest','frac']].agg(['mean','count']).round(3).to_string())
far=x[x.left>50]; q=far.groupby(['ep','side','close'])[['any','newest']].agg(['any','mean']); print('holds with steps > 50 before opening:',len(q),'with any open candidate',q['any']['any'].sum(),'newest open',q['newest']['any'].sum())
print('\n=== human regrasps in unseen demos vs ④ plans (pose at the re-close)'); print(rr.round(1).to_string()); print(rr[['human_px','human_deg','best_px','best_deg','med_px','med_deg','closed_best_px','closed_best_deg']].median().round(1).to_dict(),'best plan nearer to the human re-close than staying by >= 3 px:',(rr.best_px<rr.human_px-3).sum(),'/',len(rr),'; <= 1.5 deg:',(rr.best_deg<=1.5).sum(),'; before the hand opens:',(rr.closed_best_px<rr.human_px-3).sum(),'/',rr.closed_best_px.notna().sum())
