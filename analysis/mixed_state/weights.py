"""Weights of the 50 plans from the gap signals, and learned from success demos only; open loop on the records (README '続き') -> out/weights.txt"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='4'
from pathlib import Path; import numpy as np,pandas as pd,torch
torch.set_num_threads(4); torch.manual_seed(0); DEV='cuda:0'
MS=Path(__file__).resolve().parent; ME=MS.parent/"plan_touch_gap"; R=ME.parents[1]; st=np.load(R/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/dataset_stats.npz'); am,sd=st['action_mean'],st['action_std']
H={'L':list(range(0,8)),'R':list(range(9,17))}; W={'L':7,'R':16}; A=np.arange(50)
B={}
for f in sorted((ME/'cache').glob('*.npz')):
    if f.name.startswith('demo_n'): continue
    d=np.load(f); P=d['P'][...,:18].astype(np.float32); T=len(P); q=np.arange(T)[:,None]-A; cut=d['cut']; ok=(q>=0)&(cut[np.maximum(q,0)]==cut[:,None])
    B[f.stem]=dict(C=P[np.maximum(q,0),A],ok=ok,S=d['S'][:,:18],x=d['x'][:,:18],m=dict(np.load(ME/'m'/f.name)))
D=[t for t in B if t.startswith('demo_c')]
_oc=pd.read_csv(ME.parent/'rl_data_audit/out/closes_all.csv'); _oc=_oc[_oc.n==1].set_index(['run','side'])
for t in B:
    if t.startswith('old'):
        _,r,h=t.split('__'); k=max(0,int(_oc.loc[(r,h)].close)-60); z=dict(np.load(MS/f'sig/old__{r}.npz')); B[t]['m'].update({n:v[k:k+len(B[t]['S'])] for n,v in z.items()})
    else: B[t]['m'].update(dict(np.load(MS/f'sig/{t}.npz')))
    for h in 'LR':
        if len(B[t]['m'][f'M+_{h}'])!=len(B[t]['S']): raise SystemExit(t)
e0=np.mean([np.abs(B[t]['C'][:-1,0]-B[t]['x'][:-1])[:,H['L'][:7]+H['R'][:7]].mean() for t in D]); e1=np.mean([np.abs(B[t]['C'][:-1,0]-B[t]['x'][1:])[:,H['L'][:7]+H['R'][:7]].mean() for t in D]); L=[f'index check: newest plan step 0 against pose t {e0:.3f}, t+1 {e1:.3f} (SD)']
def norm(w,ok): w=np.where(ok,w,0); return w/w.sum(1,keepdims=True)
old,new=np.exp(.01*A),np.exp(-1.*A)     # plan of age a
QQ={(s,h):np.concatenate([B[t]['m'][f'{s}_{h}'] for t in D]) for s in ('E+','G+','M+','J+') for h in 'LR'}
Q={(s,h):np.nanquantile(np.concatenate([B[t]['m'][f'{s}_{h}'] for t in D]),[.5,.99]) for s in ('D','E','E+','G+') for h in 'LR'}
def g(b,s,h): lo,hi=Q[s,h]; return np.clip(np.nan_to_num((b['m'][f'{s}_{h}']-lo)/(hi-lo)),0,1)
FE=[f'{s}{x}' for s in ('D','Darm','Dgrip','E','Enew') for x in ('_1_5','_6_20','_21_49')]+['E+','G+']
feat=lambda b,h:np.stack([np.nan_to_num(b['m'][f'{s}_{h}']) for s in FE],1).astype(np.float32)
# learned: 5-fold over demos; records use the mean of the 5 nets
nets={}; fold={t:i%5 for i,t in enumerate(D)}; loss={}
for h in 'LR':
    F={t:feat(B[t],h) for t in D}; mu,s_=np.concatenate(list(F.values())).mean(0),np.concatenate(list(F.values())).std(0)+1e-6; nets[h]=(mu,s_,[])
    for k in range(0 if 'sweep' in __import__('sys').argv else 5):
        tr=[t for t in D if fold[t]!=k]; cat=lambda fn:torch.as_tensor(np.concatenate([fn(t)[50:] for t in tr]),device=DEV)
        X=cat(lambda t:(F[t]-mu)/s_); C=cat(lambda t:B[t]['C'][...,H[h]]); Y=cat(lambda t:B[t]['x'][:,H[h]])
        n=torch.nn.Sequential(torch.nn.Linear(len(FE),32),torch.nn.ReLU(),torch.nn.Dropout(.2),torch.nn.Linear(32,50)).to(DEV); o=torch.optim.AdamW(n.parameters(),1e-3,weight_decay=1e-2)
        for _ in range(1500):
            i=torch.randint(len(X),(512,),device=DEV); l=((n(X[i]).softmax(1)[...,None]*C[i]).sum(1)-Y[i]).abs().mean(); o.zero_grad(); l.backward(); o.step()
        nets[h][2].append(n.eval())
def learned(t,h):
    mu,s_,N=nets[h]; X=torch.as_tensor((feat(B[t],h)-mu)/s_,device=DEV); N=[N[fold[t]]] if t in fold else N
    with torch.no_grad(): return torch.stack([n(X).softmax(1) for n in N]).mean(0).cpu().numpy()
def weight(t,h,how):
    b=B[t]; ok=b['ok']; o,n=norm(np.broadcast_to(old,ok.shape),ok),norm(np.broadcast_to(new,ok.shape),ok)
    if how in('now','rule'): return o
    if how=='newest first': return n
    if how=='learned': return norm(learned(t,h),ok)
    if isinstance(how,tuple):
        n_,lo,hi=how; v=1
        for s in n_.split(' x '): a,z=np.nanquantile(QQ[s,h],[lo,hi]); v=v*np.clip(np.nan_to_num((b['m'][f'{s}_{h}']-a)/(z-a)),0,1)
        return (1-v)[:,None]*o+v[:,None]*n
    v=g(b,'E+',h)*g(b,'G+',h) if how=='E+ x G+' else g(b,how,h); return (1-v)[:,None]*o+v[:,None]*n
SW=[(s,lo,hi) for s in ('M+','J+','E+') for lo,hi in ((.5,.99),(.95,.99),(.8,.99),(.9,.99),(.8,.95),(.9,.95),(.95,.97))]
HOW=['now','newest first','rule','D','E','E+','G+','E+ x G+','learned']
import sys
if 'sweep' in sys.argv: HOW=['now','rule']+SW
c=pd.read_csv(ME/'out/closes.csv'); c=c[c.tag.isin(B)]; d=pd.read_csv(ME/'out/confirm.csv'); oc=pd.read_csv(ME.parent/'rl_data_audit/out/closes_all.csv'); oc=oc[oc.n==1].set_index(['run','side'])
O={}
for how in HOW:
    for t in B:
        for h in (t[-1] if t.startswith('old') else 'LR'):
            w=weight(t,h,how); y=(w[...,None]*B[t]['C'][...,H[h]]).sum(1); O[how,t,h]=(y*sd[H[h]]+am[H[h]],w)
def ruleopen(t,h,k0,k1):   # steps in [k0,k1) where the present gripper rule asks to open
    b=B[t]; S=b['S'][:,W[h]]; r=[]
    for i in range(k0,k1):
        j=i
        while j>0 and S[j-1]<.025: j-=1
        a=np.arange(0,min(50,i-(j+3)+1)) if i-(j+3)+1>0 else np.arange(0)
        a=a[b['ok'][i,a]]; r.append(len(a)>=3 and (np.exp(-a)@b['C'][i,a,W[h]]/np.exp(-a).sum()*sd[W[h]]+am[W[h]])>.035)
    return np.array(r,bool)
def opens(how,t,h,k0,k1): return ruleopen(t,h,k0,k1) if how=='rule' else O[how,t,h][0][k0:k1,7]>.035
miss=c[(c.grp=='trial')&(c.n==1)&(c.miss==1)]; firm=c[c.grp.isin(['trial','other'])&(c.miss==0)&(c.end-c.close>=40)]; df=c[(c.grp=='demo_c')&(c.miss==0)&(c.end-c.close>=40)]; f1=c[c.grp.isin(['trial','other'])&(c.n==1)]
om=[]; of=[]
for r in d.itertuples():
    k=oc.loc[(r.run,r.h)]; t=f'old__{r.run}__{r.h}'; a=min(60,k.close); (om if r.miss==1 else of if r.miss==0 else []).append((t,r.h,a,min(a+k.held,len(B[t]['S']))))
def delay(how,r,far=10):
    a=max(r.close-30,0); y=lambda x:O[x,r.tag,r.h][0][a:r.close+far,7]<.025; p,m=np.flatnonzero(y('now')),np.flatnonzero(y('now' if how=='rule' else how)); return None if not len(p) else (m[0]-p[0] if len(m) else 99)
L+=['pose error on unseen demos, L1 in SD (steps >= 50), both hands: '+', '.join(f"{x} {np.mean([np.abs((O[x,t,h][0]-am[H[h]])/sd[H[h]]-B[t]['x'][:,H[h]])[50:].mean() for t in D for h in 'LR']):.4f}" for x in HOW if x!='rule'),
 'mean age of the plans used, demos / real misses k 3-9: '+', '.join(f"{x} {np.mean([(O[x,t,h][1]@A)[50:].mean() for t in D for h in 'LR']):.0f}/{np.mean([(O[x,r.tag,r.h][1]@A)[r.close+3:min(r.close+10,r.end)].mean() for r in miss.itertuples()]):.0f}" for x in HOW if x!='rule'),
 '','(a1) misses of 12-24 opened k 3..20 (recorded hand opened at median 13: later ones are cut) | (a2) misses of 12-15..20, hand stayed closed | (b) first closes <= 3 steps late, own runs / demos, median delay | (c) firm wrongly opened own / old | (d) demos | (e) arm step p99 deg']
for x in HOW:
    a1=[opens(x,r.tag,r.h,r.close+3,min(r.close+21,r.end)).any() for r in miss.itertuples()]; ob=[(opens(x,t,h,k+3,min(k+21,e)),e-k) for t,h,k,e in om]; a2=[y.any() for y,_ in ob]
    b=[z for z in (delay(x,r) for r in f1.itertuples()) if z is not None]; bd=[z for z in (delay(x,r) for r in c[(c.grp=='demo_c')&(c.n==1)].itertuples()) if z is not None]
    fo=[opens(x,r.tag,r.h,r.close+8,max(r.close+9,r.end-20)).any() for r in firm.itertuples()]; ff=[opens(x,t,h,k+8,max(k+9,e-(20 if e<len(B[t]['S']) else 0))).any() for t,h,k,e in of]; fd=[opens(x,r.tag,r.h,r.close+8,max(r.close+9,r.end-20)).any() for r in df.itertuples()]
    p=np.concatenate([np.abs(np.diff(O[x,t,h][0][:,:7],axis=0)).max(1) for t in B if t.startswith('real') for h in 'LR'])
    L.append(f"{str(x):25s} (a1) {sum(a1)}/{len(a1)} (a2) {sum(a2)}/{len(a2)} | (b) {np.mean(np.array(b)<=3):.0%} of {len(b)}, demos {np.mean(np.array(bd)<=3):.0%} of {len(bd)}, median {np.median(b):.0f}/{np.median(bd):.0f}, late>10 {np.sum(np.array(b)==99)} | (c) {sum(fo)}/{len(fo)} old {sum(ff)}/{len(ff)} | (d) {sum(fd)}/{len(fd)} | (e) {np.rad2deg(np.percentile(p,99)):.2f}"+(' (arm as now)' if x=='rule' else ''))
L.append('a2: hand still closed 20 steps after the close: %d/%d'%(sum(e-k>=21 for _,_,k,e in om),len(om)))
(MS/'out/weights.txt').write_text('\n'.join(L)); print('\n'.join(L))
