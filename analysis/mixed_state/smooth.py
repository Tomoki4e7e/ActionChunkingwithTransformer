"""smooth_design.md: smoothed mixing (A) and per-plan trust (B) against the present gripper rule -> out/smooth.csv, out/smooth.txt"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys; from pathlib import Path; from multiprocessing import Pool; import numpy as np,pandas as pd
ME=Path(__file__).resolve().parent; G=ME.parent/'plan_touch_gap'; st=np.load(ME.parents[1]/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/dataset_stats.npz'); am,sd=st['action_mean'],st['action_std']
AG=np.arange(50); OLD=np.exp(.01*AG); NEW=np.exp(-1.*AG); H={'L':list(range(0,8)),'R':list(range(9,17))}; W={'L':7,'R':16}
oc=pd.read_csv(ME.parent/'rl_data_audit/out/closes_all.csv'); oc=oc[oc.n==1].set_index(['run','side']); B={}
for f in sorted((ME/'c18').glob('*.npz')):
    d=np.load(f); t=f.stem; b=dict(C=d['C'].astype(np.float32),ok=d['ok'],S=d['S'])
    if t.startswith('old'): _,r,h=t.split('__'); k=max(0,int(oc.loc[(r,h)].close)-60); z=np.load(ME/f'sig/old__{r}.npz'); b['M']={h:z[f'M+_{h}'][k:k+len(b['S'])]}; b['J']={h:z[f'J+_{h}'][k:k+len(b['S'])]}
    else: z=np.load(ME/f'sig/{t}.npz'); b['M']={h:z[f'M+_{h}'] for h in 'LR'}; b['J']={h:z[f'J+_{h}'] for h in 'LR'}
    B[t]=b
Dm=[t for t in B if t.startswith('demo')]; QM={h:np.concatenate([B[t]['M'][h] for t in Dm]) for h in 'LR'}
QS={'M':QM,'J':{h:np.concatenate([B[t]['J'][h] for t in Dm]) for h in 'LR'}}
norm=lambda w:w/w.sum(1,keepdims=True)
def rule(b,h):
    """hand and arm weights of ChunkPolicy._reopening_grippers"""
    T=len(b['S']); i=W[h]; wh=np.zeros((T,50)); wa=np.zeros((T,50)); closed=None; frm=None
    for t in range(T):
        a=AG[b['ok'][t]]; q=t-a; w=OLD[a].copy(); w/=w.sum(); hand=arm=w
        if b['S'][t,i]>=.025: closed=None
        else:
            closed=t if closed is None else closed; rec=q>=closed+3
            if rec.sum()>=3:
                n=np.exp(-1.*a)[rec]
                if n@b['C'][t,a[rec],i]/n.sum()*sd[i]+am[i]>.035: s,dr,go=frm or (-1,-1,-1); frm=(t-2,t,s if t-dr>=10 else go)
        if frm and not (q>=frm[0]).all(): s,dr,go=frm; f=max(0.,1-(t-dr)/10); hand=w*(q>=s); arm=w*np.where(q>=s,1.,f*(q>=go))
        wh[t,a]=hand/hand.sum(); wa[t,a]=arm/arm.sum()
    return wh,wa
def weights(b,h,m):
    ok=b['ok']; o=norm(np.where(ok,OLD,0))
    if m=='now': return o,o
    if m=='rule': return rule(b,h)
    kind,lo,hi,p,who=m[:5]; sg=m[5] if len(m)>5 else 'M'; x,y=np.nanquantile(QS[sg][h],[lo,hi]); g=np.clip(np.nan_to_num((b[sg][h]-x)/(y-x)),0,1); T=len(g)
    if kind=='A':
        n=norm(np.where(ok,NEW,0)); s=np.zeros(T); c=0.
        for t in range(T): c=float(np.clip(g[t],c-1/p,c+1/p)); s[t]=c
        mix=lambda v:(1-v)[:,None]*o+v[:,None]*n; return mix(g if who=='arm' else s),mix(s)
    def trust(r):    # weight x trust; trust of the plan of age a = product of (1-r g) over the steps after it was made
        L=np.concatenate([[0],np.cumsum(np.log(np.maximum(1-r*g,1e-6)))]); tr=np.exp(L[np.arange(T)+1][:,None]-L[np.maximum(np.arange(T)[:,None]-AG,0)+1]); return norm(np.where(ok,OLD*tr,0))
    w=trust(p); return w,(trust(p/3) if who=='slow' else w)
R_=[(.5,.99),(.9,.95)]; MET=['now','rule']+[('A',*q,N,w) for q in R_ for N in (1,3,5,10) for w in ('both','arm') if not(N==1 and w=='arm')]+[('B',*q,r,'both') for q in R_ for r in (.1,.2,.3,.5)]
c=pd.read_csv(G/'out/closes.csv'); c=c[c.tag.isin(B)]; cf=pd.read_csv(G/'out/confirm.csv'); rl=c.tag.str.startswith('real')
def ev(m):
    O={}
    for t in B:
        for h in B[t]['M']: wh,wa=weights(B[t],h,m); C=B[t]['C'][...,H[h]]; O[t,h]=(np.einsum('ta,ta->t',wh,C[...,7])*sd[W[h]]+am[W[h]],np.einsum('ta,taj->tj',wa,C[...,:7])*sd[H[h][:7]]+am[H[h][:7]])
    r=dict(method=str(m)); op=lambda t,h,a,b:(O[t,h][0][a:b]>.035).any()
    for g in ('trial','other'):
        q=c[(c.grp==g)&(c.n==1)&(c.miss==1)]; r[f'a_{g}']=f"{sum(op(x.tag,x.h,x.close+3,min(x.close+21,x.end)) for x in q.itertuples())}/{len(q)}"
        st=[np.rad2deg(np.abs(np.diff(O[x.tag,x.h][1][x.close:x.close+31],axis=0)).max(1)) for x in q.itertuples()]; r[f'armmiss_{g}']=np.percentile(np.concatenate(st),99); r[f'armmissmax_{g}']=np.concatenate(st).max()
        r[f'arm_{g}']=np.percentile(np.concatenate([np.rad2deg(np.abs(np.diff(O[t,h][1],axis=0)).max(1)) for t,h in O if t.startswith('real') and (('m4r2_trial' in t)==(g=='trial'))]),99)
        q=q[q.opened&(q.end+10<=[len(B[t]['S']) for t in q.tag])]; r[f'stay_{g}']=f"{sum((O[x.tag,x.h][0][x.end:x.end+10]>=.025).all() for x in q.itertuples())}/{len(q)}"
        q=c[(c.grp==g)&(c.miss==0)&(c.end-c.close>=40)]; r[f'c_{g}']=f"{sum(op(x.tag,x.h,x.close+8,max(x.close+9,x.end-20)) for x in q.itertuples())}/{len(q)}"
    q=c[(c.grp=='demo_c')&(c.miss==0)&(c.end-c.close>=40)]; r['d_demo']=sum(op(x.tag,x.h,x.close+8,max(x.close+9,x.end-20)) for x in q.itertuples()); a=n=0
    for x in cf[cf.miss==1].itertuples():
        k=oc.loc[(x.run,x.h)]; t=f'old__{x.run}__{x.h}'; s=min(60,k.close); a+=op(t,x.h,s+3,min(s+21,s+k.held,len(B[t]['S']))); n+=1
    r['a_old']=f'{a}/{n}'; r['_cross']={}
    for g in ('trial','other','demo_c'):
        for x in c[(c.grp==g)&(c.n==1)].itertuples(): s=max(x.close-30,0); k=np.flatnonzero(O[x.tag,x.h][0][s:x.close+10]<.025); r['_cross'][g,x.tag,x.h]=k[0] if len(k) else 99
    return r
if 'round2' in sys.argv: MET=['now','rule']+[('B',*q,r,w,g) for g in 'MJ' for q in ((.9,.95),(.95,.97),(.95,.99),(.97,.99),(.98,.995)) for r in (.5,.7,1.) for w in ('both','slow')]
OUT='smooth2' if 'round2' in sys.argv else 'smooth'
if __name__=='__main__':
    with Pool(6) as p: R=p.map(ev,MET,chunksize=1)
    b0=R[0]['_cross']
    for r in R:
        x=r.pop('_cross')
        for g in ('trial','other','demo_c'): v=[x[k]-b0[k] for k in b0 if k[0]==g and b0[k]<99]; r[f'b_{g}']=round(100*np.mean(np.array(v)<=3))
    d=pd.DataFrame(R); d.to_csv(ME/f'out/{OUT}.csv',index=False,float_format='%.3f'); pd.set_option('display.width',260,'display.max_columns',40); k=['method','a_old','a_other','b_other','b_demo_c','d_demo','c_other','armmiss_other','arm_other','stay_other','a_trial','b_trial','c_trial','armmiss_trial','armmissmax_trial','arm_trial','stay_trial']; s=d[k].round(2).to_string(index=False); print(s); (ME/f'out/{OUT}.txt').write_text(s)
