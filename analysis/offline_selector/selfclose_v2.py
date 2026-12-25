"""Test 6: modality_gate/agg_compare.selfclose (same 115 scenes, same touch / image assumptions, touch 'hold') with the selectors; the critic of the fold that did not see the run. -> out_v2/selfclose.csv"""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'modality_gate'))
from live_v2 import *
import torch,time
import agg_compare as AC; from concurrent.futures import ThreadPoolExecutor
E_,Rr,lv,ARM_,COL,events,real_episodes,Wn,LEAD=AC.E,AC.R,AC.live,AC.ARM,AC.COL,AC.events,AC.real_episodes,AC.W,AC.LEAD
guard(); p=E_.Policy(CK); net=p.model.model; keep=[]; net.transformer.encoder.register_forward_hook(lambda m,i,o:keep.append(torch.stack([o[3:].mean(0),o[1],o[2]],1).float().cpu().numpy()))
M=Models(); ix=np.load(OUT/'scores/index.npz'); fold={n:int(f) for n,f in zip(ix['names'],ix['judge'])}; rules=['ref']+testset(); todo=Rr.scenes()[:AC.LIMIT]; am,sd=p.stats['action_mean'][:18],p.stats['action_std'][:18]; N=LEAD+Wn; rows=[]; t0=time.time(); print(len(todo),'scenes;',sum('eval_'+q[0] in fold for q in todo),'from runs of the data set')
for a in range(0,len(todo),8):
    guard(); data=[]
    with ThreadPoolExecutor(4) as pool:
        for run,side,c,mode in todo[a:a+8]:
            e=next(real_episodes(str(ONLINE/f'eval_{run}'))); c0=c-LEAD; ts=range(max(0,c0-49),min(c+LEAD+1,len(e['S']))); data.append(dict(run=run,side=side,c=c,c0=c0,mode=mode,S=e['S'].astype(np.float64),ts=ts,img=list(pool.map(e['img'],ts)),fold=fold.get('eval_'+run,0)))
    with torch.inference_mode():
        feats,base=[],[]
        for d in data: base.append(sum(len(f) for f in feats)); k0=d['c0']-d['ts'].start; fr=torch.stack([torch.from_numpy(np.ascontiguousarray(im)).permute(2,0,1).float().div(255) for im in d['img'][k0:]]).cuda(); f,pos=p.backbone(p.model.image_input(fr[:,None])[:,0]); feats.append(f[0]); poss=pos[0]
        fixed=Rr.Fixed(); fixed.features,fixed.pos=torch.cat(feats),poss
    rolls=[dict(d=d,i=i,q=q,pol=Rr.make_policy(1.,10) if q=='ref' else None,grip=lv.BinaryGrippers(),cmd=[],g=[],own=-1) for i,d in enumerate(data) for q in rules]; nr=len(rules)
    bank=Bank(M,['avg' if r['q']=='ref' else r['q'] for r in rolls],[r['d']['fold'] for r in rolls],np.stack([r['d']['S'][:5].mean(0) for r in rolls]),[d['S'][:max(d['ts'].start,1)] for d in data for _ in rules])
    for i,d in enumerate(data):
        S,c0=d['S'],d['c0']; s0=d['ts'].start; keep.clear(); pre=p(S[s0:c0].astype(np.float32),d['img'][:c0-s0],None); F=np.concatenate(keep); idx=np.arange(i*nr,(i+1)*nr); x=S[c0].copy(); o=Rr.TAC['R' if d['side']=='L' else 'L']; x[o]=S[c0-1,o]
        for k in range(len(pre)):
            bank.step(idx,np.repeat(S[s0+k][None],nr,0),np.repeat(F[k][None],nr,0),np.repeat(pre[k][None],nr,0)); Rr.step(rolls[i*nr]['pol'],pre[k],S[s0+k])
        for n in idx: rolls[n]['x']=x.copy(); bank.pick[n]=[]
    last=[len(d['img'])-(d['c0']-d['ts'].start)-1 for d in data]; dummy=torch.zeros(len(rolls),1,3,240,320,device='cuda'); net.backbones[0]=fixed
    try:
        with torch.inference_mode():
            for k in range(N):
                idx=[]
                for r in rolls:
                    d=r['d']; S,c,side=d['S'],d['c'],d['side']; r['x'][18:36]=S[min(d['c0']+k,len(S)-1),18:36]; idx.append(base[r['i']]+min(k if r['own']<0 else r['own'],last[r['i']]))
                    r['x'][Rr.TAC[side]]=S[:5,Rr.TAC[side]].mean(0) if r['own']<0 else AC.touch(S,side,c,d['mode'],k-r['own'],r['x'][Rr.WIDTH[side]]<.010)
                fixed.index=torch.tensor(idx).cuda(); Z=np.stack([r['x'] for r in rolls]); keep.clear(); P=net(p.qpos(Z,None),dummy,None)[0][...,:18].cpu().numpy()*sd+am; cmd,_=bank.step(np.arange(len(rolls)),Z,keep[0],P)
                for n,r in enumerate(rolls):
                    side=r['d']['side']; u=Rr.step(r['pol'],P[n],r['x']) if r['q']=='ref' else cmd[n]; out,_=r['grip'].apply(u,r['x']); r['cmd'].append(u); r['g'].append(out[[7,16]]); r['x'][:18]=out; r['x'][[8,17]]=out[[7,16]]/2
                    if r['own']<0 and out[Rr.WIDTH[side]]<.010: r['own']=k+1
    finally: net.backbones[0]=p.backbone
    for n,r in enumerate(rolls):
        d,side=r['d'],r['d']['side']; S,s=d['S'],ARM_[side]; cmd,g=np.stack(r['cmd']),np.stack(r['g']); own=r['own']; row=dict(rule=r['q'],run=d['run'],side=side,mode=d['mode'],fold=d['fold'],own_close=own-LEAD if own>=0 else np.nan)
        if 0<=own<=LEAD*2: pose=cmd[own-1,s]; before=cmd[own-16,s] if own>=16 else S[d['c0']+own-15,s]; row.update(events(g[own:own+Wn,COL[side]],cmd[own:own+Wn,s],pose,before))
        step=np.rad2deg(np.abs(np.diff(np.r_[S[d['c0']:d['c0']+1,:18],cmd][:,ARMS],axis=0)).max(1)); rows.append(dict(row,step95=np.quantile(step,.95),step_max=step.max(),new=np.mean([q in(1,2) for q in bank.pick[n]])))
    print(a+8,round(time.time()-t0),flush=True); pd.DataFrame(rows).to_csv(OUT2/'selfclose.csv',index=False,float_format='%.4g')
d=pd.DataFrame(rows); o=[]
for q in rules:
    x=d[d.rule==q]; r=dict(rule=q)
    for m in ('ctrl','miss','real'): g=x[x['mode']==m]; r.update({f'{m}_closed':int((g.own_close<=20).sum()),f'{m}_open20':int(((g.open>=0)&(g.open<=20)).sum()),f'{m}_open':int((g.open>=0).sum())})
    o.append(dict(r,close_med=x.own_close.median(),step95=x.step95.median(),step_max=x.step_max.max(),n=len(x)))
print(pd.DataFrame(o).round(2).to_string(index=False))
