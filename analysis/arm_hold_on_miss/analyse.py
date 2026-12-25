from common import *
FIT=dict(np.load(DATA/'scene_shift_fit.npz')); SD={'L':'left','R':'right'}; H=19; out=[]
def say(*a): print(*a); out.append(' '.join(map(str,a)))
rms=lambda d:np.rad2deg(np.sqrt((d**2).mean(-1)))
def gates(z,s):
    x=z['S'][z['t']][:,ARM[s]]; D=lambda k:z[k][:,H,ARM[s]]-x; d4,d13,dh=D('p4'),D('p13'),D('h'+s)
    r=lambda a,b:np.clip((a*b).sum(1)/np.maximum((b*b).sum(1),1e-9),0,1)
    dy=lambda d:d@FIT[f'J_{SD[s]}'][1]
    return dict(G1=r(d4,d13),G2=r(d4,dh),m13=rms(d13),m4=rms(d4),mh=rms(dh),dy13=dy(d13),dy4=dy(d4))
def longest(bad,dt=2):            # longest consecutive run, in steps
    m=c=0
    for b in bad: c=c+1 if b else 0; m=max(m,c)
    return m*dt
def auc(neg,pos): neg,pos=np.asarray(neg),np.asarray(pos); return ((pos[:,None]>neg)+.5*(pos[:,None]==neg)).mean()
C=closes(); rows=[]; fr=[]
Z={}
for i,r in C.iterrows():
    z=Z.setdefault(r.run,dict(np.load(OUT/f'plans/real__eval_{r.run}.npz'))); g=gates(z,r.side); k=z['t']-r.close; lim=r.held if r.open>0 else r['T']-r.close-1
    f=pd.DataFrame(g); f['k']=k; f=f[(k>=0)&(k<lim)&(k<=150)]; f['i']=i; f['side']=r.side; f['label']=r.label; f['model']=r.model; fr.append(f)
    w=f[(f.k>=6)&(f.k<=30)]
    if not len(w): print('no frames',r.run,r.side,r.label,lim); continue
    row=dict(run=r.run,side=r.side,label=r.label,model=r.model,n=len(w),m13=w.m13.median(),m4=w.m4.median(),dy13=w.dy13.median(),dy4=w.dy4.median())
    for G in ('G1','G2'): row|={G:w[G].median(),G+'_A':(w[G]*w.m13).median(),G+'_dy':(w[G]*w.dy13).median(),G+'_hold':longest((w[G]<.5)&(w.m13>=1))>=5,G+'_num':(w[G]*w.m13).sum()}
    row['den']=w.m13.sum(); rows.append(row)
F=pd.concat(fr); d=pd.DataFrame(rows); d.to_csv(OUT/'closes_gate.csv',index=False,float_format='%.4g')
say('closes used:',d.groupby(['label','side']).size().to_dict())
def demo_table():
    rows=[]; fr=[]; sys.path.insert(0,str(ROOT/'analysis/progress_encoder')); from segment import holds
    pat=np.load(ROOT/'log/tactile_empty_pattern/both.npz')
    for f in sorted((OUT/'plans').glob('demo_*.npz')):
        z=dict(np.load(f)); S=z['S']; t=z['t']; T=[]
        for s,n in (('L','left'),('R','right')):
            c=S[:,TAC[s]]-S[:5,TAC[s]].mean(0); u=pat[n+'_u']; T.append((c-(c@u)[:,None]*u)/1000)
        hd=holds(dict(joint=S[::2,:18],touch=np.concatenate(T,1)[::2],t=np.arange(len(S[::2]))))      # 0.2 s frames
        hands=hd[np.minimum(t//2,len(hd)-1)].sum(1); gs={s:gates(z,s) for s in 'LR'}; e={}
        for m in ('m4','m13','G1','G2'):
            c=z['p4' if m=='m4' else 'p13'].astype(float).copy()
            if m[0]=='G':
                for s in 'LR': x=S[t][:,None,ARM[s]]; c[...,ARM[s]]=x+gs[s][m][:,None,None]*(c[...,ARM[s]]-x)
            e[m]=np.array([np.rad2deg(np.abs(c[j,:min(30,len(S)-1-q),[*range(7),*range(9,16)]].T-S[q+1:q+1+min(30,len(S)-1-q)][:,[*range(7),*range(9,16)]]).mean()) for j,q in enumerate(t)])
        fr.append(pd.DataFrame(dict(ep=f.stem,t=t,hands=hands,**e)))
        for s in 'LR':
            g=gs[s]; row=dict(ep=f.stem,side=s,n=len(t),den=g['m13'].sum())
            for G in ('G1','G2'): row|={G+'_num':(g[G]*g['m13']).sum(),G+'_long':longest((g[G]<.5)&(g['m13']>=1)),G+'_tot':2*((g[G]<.5)&(g['m13']>=1)).sum()}
            for G in ('G1','G2'):
                for h in (0,1,2): q=hands==h; row|={f'{G}_num{h}':(g[G]*g['m13'])[q].sum(),f'den{h}':g['m13'][q].sum()}
            rows.append(row)
    return pd.DataFrame(rows),pd.concat(fr)
q,E=demo_table(); q.to_csv(OUT/'demos_gate.csv',index=False,float_format='%.4g'); E.to_csv(OUT/'demos_err.csv',index=False,float_format='%.4g')
em,gr=d[d.label=='empty'],d[d.label=='grasp']; err=lambda G,x:x[G].mean()
E2=E[E.hands==2]; TS=E[E.ep.str.startswith('demo_test')&(E.hands==2)]
say('demo episodes',E.ep.nunique(),'frames',len(E),'two-hand',len(E2))
for G in ('G1','G2'):
    say(f'\n===== {G}')
    a=auc(em[G],gr[G]); al,ar=[auc(em[em.side==s][G],gr[gr.side==s][G]) for s in 'LR']
    say(f'1 AUC both {a:.2f}  L {al:.2f}  R {ar:.2f}  ->',a>=.9 and min(al,ar)>=.8)
    say('   by the model that ran:',{m:round(auc(em[em.model==m][G],gr[gr.model==m][G]),2) for m in ('m4','m13')})
    ratio=em[G+'_A'].median()/em.m13.median()
    say(f"2 misses: median g {em[G].median():.2f} (IQR {em[G].quantile(.25):.2f}-{em[G].quantile(.75):.2f}); motion A {em[G+'_A'].median():.2f} deg, 13 {em.m13.median():.2f}, 4 {em.m4.median():.2f}; ratio {ratio:.2f} ->",em[G].median()<=.3 and ratio<=.5)
    say(f"   image motion (px, minus = up): A {em[G+'_dy'].median():.1f}, 13 {em.dy13.median():.1f}, 4 {em.dy4.median():.1f}; grasps: A {gr[G+'_dy'].median():.1f}, 13 {gr.dy13.median():.1f}, 4 {gr.dy4.median():.1f}")
    v=gr[G+'_num'].sum()/gr.den.sum(); say(f"3 grasps: median g {gr[G].median():.2f} (IQR {gr[G].quantile(.25):.2f}-{gr[G].quantile(.75):.2f}); effective speed {v:.2f}; false holds {gr[G+'_hold'].sum()}/{len(gr)} (misses held {em[G+'_hold'].sum()}/{len(em)}) ->",v>=.8 and gr[G+'_hold'].mean()<=.1)
    sp={s:q[q.side==s][G+'_num'].sum()/q[q.side==s].den.sum() for s in 'LR'}; ep=q.groupby('ep')[G+'_long'].max(); tot=q.groupby('ep')[G+'_tot'].max()
    say(f"4 demos: effective speed L {sp['L']:.2f} R {sp['R']:.2f}; episodes with a false hold >= 1 s {(ep>=10).sum()}/{len(ep)}; longest per episode median {ep.median()/10:.1f} s; total per episode median {tot.median()/10:.1f} s ->",min(sp.values())>=.8 and (ep>=10).mean()<=.2)
    say('   effective speed by number of holding hands (0,1,2):',{s:[round(q[q.side==s][f'{G}_num{h}'].sum()/q[q.side==s][f'den{h}'].sum(),2) for h in (0,1,2)] for s in 'LR'})
    say(f"5 arm error (deg): all A {err(G,E):.2f} 13 {err('m13',E):.2f} 4 {err('m4',E):.2f}; two-hand A {err(G,E2):.2f} 13 {err('m13',E2):.2f} 4 {err('m4',E2):.2f} (test split only A {err(G,TS):.2f} 13 {err('m13',TS):.2f} 4 {err('m4',TS):.2f}) ->",err(G,E)-err('m13',E)<=.3 and err(G,E2)-err('m13',E2)<=.3)
say('\n===== robot dressing frames: runs with both first closes firm, after the later close + 30, both hands closed')
R=pd.read_csv(REAL/'runs.csv'); ok=R[(R.L1=='firm')&(R.R1=='firm')].run; n=0; D=[]
for run in ok:
    c=C[(C.run==run)]; 
    if len(c)<2: continue
    z=Z[run]; a=c.close.max()+30; b=min(r.close+(r.held if r.open>0 else 10**6) for r in c.itertuples()); m=(z['t']>=a)&(z['t']<b)
    for s in 'LR':
        g=gates(z,s)
        if m.sum(): D.append(dict(run=run,side=s,den=g['m13'][m].sum(),**{G:(g[G]*g['m13'])[m].sum() for G in ('G1','G2')},**{G+'l':longest(((g[G]<.5)&(g['m13']>=1))[m]) for G in ('G1','G2')}))
D=pd.DataFrame(D)
for G in ('G1','G2'): say(G,'runs',D.run.nunique(),{s:round(D[D.side==s][G].sum()/D[D.side==s].den.sum(),2) for s in 'LR'},'runs with a hold >= 1 s',int((D.groupby('run')[G+'l'].max()>=10).sum()))
say('\nmedian by k'); F['kb']=(F.k//10*10).clip(upper=60)
say(F.groupby(['label','side','kb'])[['G1','G2','m13','m4','mh','dy13','dy4']].median().round(2).to_string())
(OUT/'gate.txt').write_text('\n'.join(out)+'\n')
