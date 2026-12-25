"""Tests 1, 2, 5, part of 4, picks per phase, seed agreement, Q quality -> out/eval_open.csv, out/picks.csv, printed tables. Definitions as rl_data_audit/open_rules(_eval).py."""
from data import *
import re; ONLY=os.environ.get('ONLY','')
SD=OUT/'scores'; pd.set_option('display.width',250,'display.max_columns',60,'display.max_rows',300); rng=np.random.default_rng(0)
eps=load(); ix=np.load(SD/'index.npz'); st=np.r_[0,np.cumsum(ix['n'])]; pos={e['name']:i for i,e in enumerate(eps)}; assert list(ix['names'])==[e['name'] for e in eps]
B=np.load(SD/'BEH.npz'); cok=np.concatenate([e['cok'] for e in eps]); supp=(B['dist']<=1)&(B['pg']>=.01)&cok; Kw=np.concatenate([np.stack([e['K'][:,:,0,W[s]] for s in 'LR'],-1) for e in eps]); arm=np.concatenate([e['K'][:,:,0][...,ARMS] for e in eps])
c=pd.read_csv(AUD/'open_rules_closes.csv'); c['ep']=c.run.str.replace(r'^demo_(test|eval)__','',regex=True).map(pos); c=c[c.ep.notna()].astype({'ep':int}); c['nat']=~c.staged&(c.src!='demo')
ind=pd.read_csv(AUD/'touch_history2_scores.csv'); ind=ind[ind.sel=='wide'].drop_duplicates(['run','side'])[['run','side','y']] if 'wide' in set(ind.sel) else ind.drop_duplicates(['run','side'])[['run','side','y']]
c=c.merge(ind,on=['run','side'],how='left'); c.loc[c.n!=1,'y']=np.nan
def first_open(ch):
    out=[]
    for r in c.itertuples():
        e=eps[r.ep]; T=e['T']; stop=min(T,(r.open+10 if r.H==r.open else r.H) if r.label=='firm' else r.open); t=np.arange(r.close+3,stop); g=st[r.ep]+t; w=Kw[g,ch[g],'LR'.index(r.side)]; k=np.flatnonzero(w>.035); out.append(t[k[0]] if len(k) else NONE)
    return np.array(out)
def summary(f,name):
    d=f-c.close.values; ok=lambda m,h:((f<NONE)&(d<=h))[m].sum(); mi=c.label=='miss'; fi=c.label=='firm'; wr=f<c.H-20; n=c.nat; o=dict(cfg=name); m=n&mi&(c.n==1); o.update(first10=ok(m,10),first20=ok(m,20),of=m.sum()); m=n&mi&(c.n>1); o.update(later20=ok(m,20)); o['wrong']=(wr&n&fi).sum(); o['wrong60']=(wr&n&fi&(d<=60)).sum(); o['wrong%']=100*(wr&n&fi).sum()/(n&fi).sum()
    m=c.staged&mi; o.update(stg20=ok(m&(c.n==1),20)); o['demo_wrong']=(wr&(c.src=='demo')&fi).sum(); m4=c.src=='m4'; o['m4_first20']=ok(m4&mi&(c.n==1),20); o['m4_wrong']=(wr&m4&fi).sum()
    o['ind_miss20']=ok(n&(c.y==1),20); o['ind_wrong']=(wr&n&(c.y==0)&fi).sum(); o['J']=o['first20']/o['of']-o['wrong%']/100; return o
# phases per step (natural runs)
ph=np.full(st[-1],'',object); nat=np.zeros(st[-1],bool); m4=np.zeros(st[-1],bool)
for i,e in enumerate(eps):
    a=slice(st[i],st[i+1]); p=np.full(e['T'],'other',object); q=e['closes']; first=min([x['close'] for x in q] or [e['T']]); p[:max(first-5,0)]='1 reach'; hd=e['R1'][3]; p[hd.sum(0)==1]='4 hold'; p[hd.sum(0)==2]='5 pull-up'
    for x in q: p[max(x['close']-5,0):x['close']+3]='2 close'
    for x in q:
        if x['label'] in('empty','none'): z=np.arange(x['close']+3,min(x['close']+21,x['open'] if x['open']>0 else e['T'],e['T'])); p[z]='3 empty'
    p[:50]='start'; ph[a]=p; nat[a]=e['real'] and not e['staged']; m4[a]=e['m4']
def picks(ch,name,mask=nat): return [dict(cfg=name,phase=p,n=int((mask&(ph==p)).sum()),**{NAMES[k]:100*(ch[mask&(ph==p)]==k).mean() for k in range(6)}) for p in ('1 reach','2 close','3 empty','4 hold','5 pull-up')]
def jump(ch):
    j=[]
    for i,e in enumerate(eps):
        if e['src']=='demo_train' or e.get('staged'): continue
        t=np.arange(st[i]+50,st[i+1]); a=arm[t,ch[t]]; j.append(np.rad2deg(np.abs(np.diff(a,axis=0)).max(1)))
    j=np.concatenate(j); return np.quantile(j,.95),j.max()
def choose(q,mask): q=np.where(supp if mask else cok,q,-1e9); r=q.argmax(-1); return np.where((supp if mask else cok).any(1),r,0)
def boot(fa,fb,B=2000):
    """J(a)-J(b), mean over seeds; run-level bootstrap on the natural runs"""
    G=[]; n=c[c.nat]; idx=n.groupby('run').indices; nn=np.flatnonzero(c.nat.values)
    for r,i in idx.items():
        i=nn[i]; mi=(c.label.values[i]=='miss')&(c.n.values[i]==1); fi=c.label.values[i]=='firm'; v=lambda F:[np.mean([((f[i]-c.close.values[i])<=20)[mi].sum() for f in F]),np.mean([(f[i]<c.H.values[i]-20)[fi].sum() for f in F])]; G.append([mi.sum(),fi.sum()]+v(fa)+v(fb))
    G=np.array(G,float); s=np.vstack([G.sum(0),G[rng.integers(0,len(G),(B,len(G)))].sum(1)]); j=lambda k:s[:,2+k]/s[:,0]-s[:,3+k]/s[:,1]; d=j(0)-j(2); return f'{d[0]:+.3f} [{np.percentile(d[1:],2.5):+.3f}, {np.percentile(d[1:],97.5):+.3f}]'
def auc(p,q): return ((p[:,None]>q).mean()+.5*(p[:,None]==q).mean())
if __name__=='__main__':
    rows=[];PK=[];F={}; N=st[-1]; fixed={n:np.full(N,k) for k,n in enumerate(NAMES)}
    print('support, share of steps in which a candidate is inside (natural runs / ④ runs / demos test)'); isd=~nat&~np.concatenate([[bool(e.get('staged')) or e['src']=='demo_train']*e['T'] for e in eps]); print(pd.DataFrame({k:supp[m&(ph!='start')].mean(0) for k,m in (('natural',nat),('m4',m4),('demos',isd))},index=NAMES).T.round(2).to_string()); print('no candidate inside:',{k:round(float((~supp[m&(ph!='start')].any(1)).mean()),3) for k,m in (('natural',nat),('m4',m4),('demos',isd))}); print('logged segment inside (arm):',round(float((B['own'][nat]<=1).mean()),3)); print('per phase, natural'); print(pd.DataFrame({p:supp[nat&(ph==p)].mean(0) for p in ('1 reach','2 close','3 empty','4 hold','5 pull-up')},index=NAMES).T.round(2).to_string())
    for r in ('a','b','c'): rows.append(summary(c[r].values,{'a':'REF average','b':'REF robot rule','c':'REF newest'}[r])); F[r]=c[r].values
    for n,ch in fixed.items(): f=first_open(ch); rows.append(dict(summary(f,'fixed '+n),j95=jump(np.where(cok[np.arange(N),ch],ch,0))[0],jmax=jump(np.where(cok[np.arange(N),ch],ch,0))[1]))
    for s in range(3):
        ch=choose(np.random.default_rng(s).random((N,6)),False); f=first_open(ch); F.setdefault('RND',[]).append(f); a,b=jump(ch); rows.append(dict(summary(f,f'RND s{s}'),j95=a,jmax=b))
    agree=[]; CH={}
    for g in sorted(SD.glob('*-*.npz'),key=lambda x:(x.stem.split('-')[0],x.stem)):
        n=g.stem
        if n[:4]=='SIZE' or (ONLY and not re.search(ONLY,n)): continue
        z=np.load(g); q=z['q']
        for mask in ((True,False) if n[:3]!='SUP' and 'low' not in n else (False,)):
            tag=n+('' if mask else ' nomask'); C=[choose(q[s],mask) for s in range(3)]; CH[tag]=C; F[tag]=[first_open(ch) for ch in C]
            for s in range(3): a,b=jump(C[s]); rows.append(dict(summary(F[tag][s],f'{tag} s{s}'),j95=a,jmax=b,top=100*np.bincount(C[s][nat&(ph!='start')],minlength=6).max()/(nat&(ph!='start')).sum()))
            PK+= [r for s in range(3) for r in picks(C[s],f'{tag} s{s}')]
            m=nat&(ph!='start'); share=[np.bincount(C[s][m],minlength=6)/m.sum() for s in range(3)]; ag=[(C[a][m]==C[b][m]).mean() for a,b in ((0,1),(0,2),(1,2))]; ex=[(share[a]*share[b]).sum() for a,b in ((0,1),(0,2),(1,2))]
            Z=np.where(cok[None,:,:,],q,np.nan)[:,m]; sc=np.nanstd(np.nanmean(Z,0),-1); sd=np.nanmean(np.nanstd(Z-np.nanmean(Z,-1,keepdims=True),0),-1); agree.append(dict(cfg=tag,agree=np.mean(ag),chance=np.mean(ex),spread_cand=np.median(sc),spread_seed=np.median(sd),spread_time=np.std(np.nanmean(Z,(0,2)))))
    d=pd.DataFrame(rows); d.to_csv(OUT/'eval_open.csv',index=False,float_format='%.4g'); print(d.round(2).to_string(index=False)); p=pd.DataFrame(PK); p.to_csv(OUT/'picks.csv',index=False,float_format='%.4g')
    p['base']=p.cfg.str[:-3]; print('\npicks per phase, %, mean over seeds'); print(p.groupby(['base','phase'])[['n']+NAMES].mean().round(0).astype(int).to_string()); print('\nchoice agreement between seeds; spread of the score over candidates / seeds / time'); print(pd.DataFrame(agree).round(3).to_string(index=False))
    print('\nJ differences (mean over seeds), run-level bootstrap 95 %')
    for a,b in (('R1-IQL-A','R1-MC-A'),('R1-IQL-B','R1-MC-B'),('R1-IQL-B','R1-IQL-A'),('R1-IQL-B','R1-IQL-N'),('R2-IQL-A','R2-MC-A'),('R2-IQL-B','R2-MC-B'),('R2-IQL-B','R2-IQL-A'),('R2-IQL-B','R2-IQL-N')):
        for t in ('',' nomask'):
            if a+t in F and b+t in F: print(f'{a}{t} - {b}{t}',boot(F[a+t],F[b+t]))
    for a,b in (('R1-IQL-B-low','R1-MC-B-low'),('R2-IQL-B-low','R2-MC-B-low'),('R2-IQL-B-low','R2-IQL-A-low'),('R2-IQL-B-low','R2-IQL-N-low')): a+=' nomask'; b+=' nomask'; print(f'{a} - {b}',boot(F[a],F[b])) if a in F and b in F else None
    for a in ('R1-IQL-A','R1-IQL-B','R2-IQL-A','R2-IQL-B','R1-IQL-B-low','R2-IQL-B-low'):
        for t in ('',' nomask'):
            for b in ('b','c','RND','SUP-A nomask'):
                if a+t in F and b in F: print(f'{a}{t} - {b}',boot(F[a+t],F[b] if isinstance(F[b],list) else [F[b]]))
    print('\nQ of the logged action vs dressed (natural runs, held out): AUC at fixed steps and 25 steps after the last first close')
    for n in ('R1-IQL-A','R1-IQL-B','R1-IQL-N','R1-MC-A','R1-MC-B','R1-MC-N'):
        if not (SD/f'{n}.npz').is_file(): continue
        q=np.load(SD/f'{n}.npz')['logged'].mean(0); o={}
        for k in (10,60,100,'after'):
            v=[(q[st[i]+(k if k!='after' else min(max([x['close'] for x in e['closes'] if x['n']==1])+25,e['T']-1))],e['dressed']) for i,e in enumerate(eps) if e['real'] and not e['staged'] and e['closes']]; v=np.array(v,float); o[k]=round(auc(v[v[:,1]==1,0],v[v[:,1]==0,0]),2)
        print(n,o)
