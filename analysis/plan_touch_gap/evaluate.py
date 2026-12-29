"""README evaluation 1-3 -> out/result.txt, out/closes.csv, out/scores.csv"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import sys; from pathlib import Path
import numpy as np,pandas as pd
ME=Path(__file__).resolve().parent; R=ME.parents[1]; sys.path.insert(0,str(R/'src'))
from reach_set_eval import contact_label
PAT=np.load(R/'log/tactile_empty_pattern/both.npz'); SD={'L':(slice(126,216),7,'left'),'R':(slice(36,126),16,'right')}
RUN={}; rows=[]
for f in sorted(p for p in (ME/'m').glob('*.npz') if not p.name.startswith('old')):
    m=dict(np.load(f)); S=np.load(ME/'cache'/f.name)['S']; tag=f.stem; RUN[tag]=m
    grp='trial' if 'm4r2_trial' in tag else 'other' if tag.startswith('real') else tag[:6]
    for h,(tac,w,key) in SD.items():
        C=S[:,tac]-S[:5,tac].mean(0); W=S[:,w]; t=1; n=0
        while t<len(S):
            if W[t]<.025 and W[t-1]>=.025:
                op=np.flatnonzero(W[t:]>.035); end=t+int(op[0]) if len(op) else len(S); a,b=min(t+8,end-5),min(end-2,t+23)
                lab=contact_label(C[a:b].mean(0),PAT[f'{key}_u']) if b-a>=3 and a>t else 'short'; n+=1
                rows.append(dict(tag=tag,grp=grp,h=h,n=n,close=t,end=end,opened=len(op)>0,label=lab)); t=end
            t+=1
c=pd.DataFrame(rows); c['miss']=c.label.map({'empty':1,'none':1,'grasp':0})
# independent labels from the owner's notes only
hum=pd.read_csv(R/'analysis/real_1224/human_labels.csv').set_index('run').human
OFF='5cm_01 5cm_04 10cm_02 10cm_04 10cm_07 10cm_08 10cm_10 12.5cm_03 12.5cm_04'.split(); BAD=set(OFF)|{'12.5cm_01','5cm_07','12.5cm_10'}
nc=c.groupby(['tag','h']).n.max()
def ind(r):
    if r.grp!='trial' or r.n!=1: return np.nan
    k=r.tag.split('trial_')[1]; u=hum[k]
    if u=='×' or (k in OFF and r.h=='R'): return 1
    if u in '★◎' and k not in BAD and nc[r.tag,r.h]==1: return 0
    return np.nan
c['ind']=c.apply(ind,axis=1)
SIG=[f'{s}{b}' for s in ('D','Darm','Dgrip','E','Enew') for b in ('','_1_5','_6_20','_21_49')]+['Ebase','touch','E+','G+']
def sig(tag,s,h): return RUN[tag][f'{s}_{h}']
def win(r,s,a=3,b=9):
    k=np.arange(r.close+a,min(r.close+b+1,r.end)); return np.nanmean(sig(r.tag,s,r.h)[k]) if len(k)>=3 else np.nan
def peak(r,s):
    v=sig(r.tag,s,r.h)[r.close:min(r.close+21,r.end)]; v=np.lib.stride_tricks.sliding_window_view(v,3).min(1) if len(v)>=3 else np.array([np.nan]); return np.nanmax(v) if np.isfinite(v).any() else np.nan
for s in SIG: c['w_'+s]=[win(r,s) for r in c.itertuples()]; c['p_'+s]=[peak(r,s) for r in c.itertuples()]
c.to_csv(ME/'out/closes.csv',index=False,float_format='%.4f')
def auc(p,n):
    p,n=np.asarray(p,float),np.asarray(n,float); p,n=p[np.isfinite(p)],n[np.isfinite(n)]
    return np.nan if not len(p) or not len(n) else ((p[:,None]>n).mean()+.5*(p[:,None]==n).mean())
rng=np.random.default_rng(0)
def ci(d,v,lab):
    y=d[lab].to_numpy(); x=d[v].to_numpy(); m=[]
    for _ in range(2000):
        i=rng.integers(0,len(d),len(d)); m.append(auc(x[i][y[i]==1],x[i][y[i]==0]))
    return np.nanpercentile(m,[2.5,97.5])
out=open(ME/'out/result.txt','w')
def pr(*a): print(*a); print(*a,file=out)
f=c[c.n==1]
pr('counts, first closes:\n',f.groupby(['grp','h','label']).size().unstack(fill_value=0).to_string())
pr('independent labels:',f.groupby(['h','ind']).size().to_dict(),' disagree with touch label:',int((f.ind.notna()&(f.ind!=f.miss)).sum()))
pr('\n1) AUC k 3-9, first closes [95 % CI]; thr = 95 % of demo_c closes; found misses / false on firm')
for h in 'RL':
    for s in SIG:
        d=f[(f.h==h)&(f.grp=='trial')&f.miss.notna()]; o=f[(f.h==h)&(f.grp=='other')&f.miss.notna()]; i=f[(f.h==h)&f.ind.notna()]; v='w_'+s
        A=lambda d,l='miss':auc(d[v][d[l]==1],d[v][d[l]==0]); lo,hi=ci(d,v,'miss')
        q={g:np.nanquantile(c[(c.grp==g)&(c.h==h)&(c.label=='grasp')]['p_'+s],.95) for g in ('demo_c','demo_n')}
        det=lambda d,g='demo_c':'%d/%d %d/%d'%((d['p_'+s][d.miss==1]>q[g]).sum(),(d.miss==1).sum(),(d['p_'+s][d.miss==0]>q[g]).sum(),(d.miss==0).sum())
        pr(f'{h} {s:11s} trial {A(d):.2f} [{lo:.2f},{hi:.2f}] | independent {A(i,"ind"):.2f} | other {A(o):.2f} || thr {q["demo_c"]:.2f}: trial {det(d)} other {det(o)} | thr(train smoothing) {q["demo_n"]:.2f}: {det(d,"demo_n")}')
pr('\nAUC by k (trial, first closes, still closed; n misses)')
for h in 'RL':
    d=f[(f.h==h)&(f.grp=='trial')&f.miss.notna()]
    for s in ('D','E','E+','G+','touch'):
        l=[]
        for k in range(-6,21,2):
            e=d[d.close+k<d.end]; x=np.array([sig(r.tag,s,h)[r.close+k] for r in e.itertuples()]); l.append(f'{k}:{auc(x[e.miss==1],x[e.miss==0]):.2f}({int((e.miss==1).sum())})')
        pr(h,s,' '.join(l))
pr('\nmedian by k: miss / firm / demo_c firm')
for h in 'RL':
    for s in ('D','E','E+','G+'):
        for g,q in (('miss',(f.grp=='trial')&(f.miss==1)),('firm',(f.grp=='trial')&(f.miss==0)),('demo',(f.grp=='demo_c')&(f.miss==0))):
            d=f[(f.h==h)&q]; pr(h,s,g,' '.join('%d:%.2f'%(k,np.nanmedian([sig(r.tag,s,h)[r.close+k] for r in d.itertuples() if r.close+k<r.end])) for k in range(-10,41,5) if any(r.close+k<r.end for r in d.itertuples())))
pr('\n3) ungated: all closed steps after a miss (k>=3, every empty close) against all other steps; share above the 99 % of demo_c steps')
for h in 'RL':
    ph={}
    for tag in RUN:
        T=len(RUN[tag]['cut']); p=np.full(T,'reach/open',object); g=c[(c.tag==tag)&(c.h==h)]
        for r in g.itertuples():
            p[r.close:r.end]='firm' if r.miss==0 else 'miss' if r.miss==1 else 'other'
            if r.miss==1: p[r.close:r.close+3]='other'
            if r.miss==0: p[r.close:min(r.close+20,r.end)]='firm k<20'
            if r.opened: p[r.end:r.end+20]='after open'
        ph[tag]=p
    for s in ('D','Darm','Dgrip','E','E_1_5','Ebase','E+','G+','touch'):
        dm=np.concatenate([sig(t,s,h) for t in RUN if t.startswith('demo_c')]); thr=np.nanquantile(dm,.99)
        for grp in ('trial','other'):
            T=[t for t in RUN if t.startswith('real') and (('m4r2_trial' in t)==(grp=='trial'))]; v=np.concatenate([sig(t,s,h) for t in T]); p=np.concatenate([ph[t] for t in T])
            sh=' '.join(f'{x}:{np.nanmean(v[p==x]>thr):.2f}' for x in ('reach/open','firm k<20','firm','miss','after open') if (p==x).any())
            pr(f'{h} {s:6s} {grp} AUC miss vs rest {auc(v[p=="miss"][::3],v[(p!="miss")&(p!="other")][::7]):.2f}, vs reach {auc(v[p=="miss"][::3],v[p=="reach/open"][::5]):.2f}, vs firm {auc(v[p=="miss"][::3],v[p=="firm"][::5]):.2f} | thr {thr:.2f} above: {sh}')
