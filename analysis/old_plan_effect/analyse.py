"""README: shift of the averaged command from the newest plan, against where the hand had to go -> out/result.txt"""
from pathlib import Path
import numpy as np,pandas as pd
ME=Path(__file__).resolve().parent; out=[]; say=lambda s='':(print(s),out.append(s)); rng=np.random.default_rng(0)
S=pd.read_csv(ME/'out/steps.csv'); C=pd.read_csv(ME/'out/closes.csv'); SK=['12.5cm_10','trial_10cm_07','trial_5cm_07']  # held skin / cloth did not move (regrasp_from_logs)
S['prev']=S.prev.fillna(''); S=S[S.run.str.contains('m4r2bin')]; C=C[C.run.str.contains('m4r2bin')]
bad=lambda r:any(r.endswith(k) for k in SK)
C['ok']=(C.label=='grasp')&~C.run.map(bad); C['miss']=C.label.isin(['empty','none'])
def boot(d,f,n=2000):     # d has run; resample runs
    g=[x for _,x in d.groupby('run')]; v=f(d); b=[]
    for _ in range(n): b.append(f(pd.concat([g[i] for i in rng.integers(0,len(g),len(g))])))
    return f'{v:+.1f} [{np.nanpercentile(b,2.5):+.1f},{np.nanpercentile(b,97.5):+.1f}]'
rm=lambda c:(lambda d:d.groupby('run')[c].mean().mean())
# end window: last 4 steps before (and at) the close, mean per close
P=['h','cmd','new','n5','pre','post']; E=S[(S.to>=-3)].groupby(['run','pos','n','label','prev']).mean(numeric_only=True).reset_index()
E['ok']=(E.label=='grasp')&~E.run.map(bad); E['miss']=E.label.isin(['empty','none']); E=E[E.ok|E.miss]
for z in 'xyz': E['d'+z]=E['cmd'+z]-E['new'+z]; E['e'+z]=E['cmd'+z]-E['n5'+z]
E['dn']=np.sqrt(E.dx**2+E.dy**2+E.dz**2); first=E[E.n==1]; re=E[(E.n>1)&E.prev.isin(['empty','none'])]
say(f'runs {E.run.nunique()}; first closes {len(first)} ({int(first.ok.sum())} held), re-closes after a miss {len(re)} in {re.run.nunique()} runs ({int(re.ok.sum())} held)')
say('\n1 shift of the command at the close (last 4 steps), command - newest plan, mm; run means')
for nm,d in (('first close, held',first[first.ok]),('first close, missed',first[first.miss]),('re-close, held',re[re.ok]),('re-close, missed',re[re.miss]),('first re-close of a run',re[re.n==2])):
    say(f'  {nm:26s} n {len(d):3d} runs {d.run.nunique():2d} | x {boot(d,rm("dx"))} y {boot(d,rm("dy"))} z {boot(d,rm("dz"))} | size {rm("dn")(d):.1f} | against the last 5 plans x {boot(d,rm("ex"))} z {boot(d,rm("ez"))} | of x: plans from before the opening {rm("prex")(d):+.1f} (weight {rm("wpre")(d):.2f}), after {rm("postx")(d):+.1f} | mean plan age {rm("age")(d):.0f}')
# targets
g1=C[(C.n==1)&C.ok].merge(E[['run','n','hx','hy','hz']],on=['run','n']); tgt=g1.groupby('pos')[['hx','hy','hz']].median(); n1=g1.groupby('pos').size()
for p in sorted(E.pos.unique()):
    if p not in tgt.index: q=re[re.ok&(re.pos==p)]; tgt.loc[p]=q[['hx','hy','hz']].median(); n1[p]=-len(q)
say('\n2 targets = hand at held first closes of the same sock position (n<0: held re-closes, none of the first closes held): '+str(n1.to_dict()))
def against(d,G):
    d=d.copy(); G=np.asarray(G,float); f=lambda k:np.linalg.norm(d[[k+z for z in 'xyz']].to_numpy()-G,axis=1); d['e_cmd'],d['e_new'],d['e_n5'],d['e_h']=f('cmd'),f('new'),f('n5'),f('h'); d['worse']=d.e_cmd-d.e_new; d['worse5']=d.e_cmd-d.e_n5; d['x_cmd']=d.cmdx-G[:,0]; d['x_new']=d.newx-G[:,0]; d['x_n5']=d.n5x-G[:,0]; d['ax']=d.x_cmd.abs()-d.x_n5.abs(); return d
for nm,d in (('first close, held',first[first.ok]),('first close, missed',first[first.miss]),('re-close, held',re[re.ok]),('re-close, missed',re[re.miss])):
    q=against(d,tgt.loc[d.pos]); say(f'  {nm:20s} distance to the target mm: command {boot(q,rm("e_cmd"))}, newest {rm("e_new")(q):.1f}, last 5 {rm("e_n5")(q):.1f} | command - newest {boot(q,rm("worse"))}, - last 5 {boot(q,rm("worse5"))} | along the leg from the target: command {boot(q,rm("x_cmd"))}, newest {boot(q,rm("x_new"))}, last 5 {boot(q,rm("x_n5"))}')
say('\n3 do re-closes with more old-plan influence miss more? (run-level bootstrap of the AUC, >.5 = larger when missed)')
q=against(re,tgt.loc[re.pos]); auc=lambda k:(lambda d:np.nan if d.ok.nunique()<2 else ((d[k][~d.ok].to_numpy()[:,None]>d[k][d.ok].to_numpy()).mean()+.5*(d[k][~d.ok].to_numpy()[:,None]==d[k][d.ok].to_numpy()).mean()))
def ba(d,k):
    g=[x for _,x in d.groupby('run')]; b=[auc(k)(pd.concat([g[i] for i in rng.integers(0,len(g),len(g))])) for _ in range(1000)]; return f'{auc(k)(d):.2f} [{np.nanpercentile(b,2.5):.2f},{np.nanpercentile(b,97.5):.2f}]'
for k,t in (('dn','size of the shift'),('dx','shift up the leg'),('worse','extra distance to the target through averaging'),('worse5','same, against the last 5 plans'),('wpre','weight of plans from before the opening'),('age','mean plan age'),('since','steps since the opening'),('e_cmd','distance of the command to the target'),('e_n5','distance of the last 5 plans to the target'),('e_h','distance of the hand to the target')): say(f'  {t:50s} all {ba(q,k)} | 2nd close only {ba(q[q.n==2],k)}')
say('\n4 while open, all steps (up to 40 before the close): command - last 5 plans towards the place of the later HELD re-close of the same cycle')
o=S[(S.n>1)&S.prev.isin(['empty','none'])&(S.label=='grasp')&~S.run.map(bad)].merge(E[['run','n','hx','hy','hz']],on=['run','n'],suffixes=('','_g')); T=o[['hx_g','hy_g','hz_g']].to_numpy(); 
for k in ('cmd','new','n5','h'): o['e_'+k]=np.linalg.norm(o[[k+z for z in 'xyz']].to_numpy()-T,axis=1)
o['w']=o.e_cmd-o.e_new; o['w5']=o.e_cmd-o.e_n5
for a,b in ((-40,-21),(-20,-11),(-10,-4),(-3,0)):
    d=o[(o.to>=a)&(o.to<=b)]; say(f'  {a:4d}..{b:3d}: hand {rm("e_h")(d):.1f}, command {rm("e_cmd")(d):.1f}, newest {rm("e_new")(d):.1f}, last 5 {rm("e_n5")(d):.1f} mm | command - newest {boot(d,rm("w"))}, - last 5 {boot(d,rm("w5"))} (runs {d.run.nunique()}; favours the command, the hand followed it)')
q.to_csv(ME/'out/recloses.csv',index=False,float_format='%.4g'); (ME/'out/result.txt').write_text('\n'.join(out)+'\n')
