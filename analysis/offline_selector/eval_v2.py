"""v2 tests 1, 2, 4 (recorded frames), 5, phases, seed agreement, bootstrap -> out_v2/eval_open.csv, picks.csv, printed tables; choices -> out_v2/choices.npz"""
from eval_open import *
from v2 import *
from rules_v2 import *
fx,rl=rules(); sc=oos(B['dist'],B['pg']); assert ((sc<=1)&cok==supp).mean()>.9999
S_={n:np.load(path('scores',n))['q'] for n in sorted({r.split('|')[0] for r in rl}) if n[:2] in('R1','R2','SU')}
CH,FR,CO=seq(eps,rl,S_,sc,cok); N=st[-1]; np.savez_compressed(OUT2/'choices.npz',rules=rl,ch=CH,fromscore=FR)
# sequential code without term = the v1 choice
for n in ('R1-IQL-B','R1-MC-B','R2-IQL-B'):
    for s in range(3): assert (CH[rl.index(f'{n}|{s}|0|1')]==choose(S_[n][s],False)).all()
assert (CH[rl.index('R1-IQL-B|0|1|1')]==choose(S_['R1-IQL-B'][0],True)).all(); print('sequential choice without the term = v1 choice: ok')
live=nat&(ph!='start'); d18=np.concatenate([pairD(e['K'])[...,0] for e in eps]); rows=[]; F={}; PK=[]; CB={}
for r in ('a','b','c'): n={'a':'REF average','b':'REF robot rule','c':'REF newest'}[r]; rows.append(dict(summary(c[r].values,n),base=n)); F[n]=[c[r].values]
def add(tag,ch,fr=None):
    f=first_open(ch); a,b=jump(ch); x=np.bincount(ch[live],minlength=6)/live.sum(); pv=np.r_[0,ch[:-1]]; co=np.nan_to_num(d18[np.arange(N),pv,ch])[live]
    rows.append(dict(summary(f,tag),base=base(tag),j95=a,jmax=b,top=100*x.max(),switch=100*(ch[1:]!=ch[:-1])[live[1:]].mean(),D=co.mean(),byscore=np.nan if fr is None else 100*fr[live].mean())); F.setdefault(base(tag),[]).append(f); CB.setdefault(base(tag),[]).append(ch); PK.extend(picks(ch,tag))
for k,n in enumerate(fx): add(n,np.where(cok[:,k],k,0))
for r,ch,fr in zip(rl,CH,FR): add(r,ch,fr)
d=pd.DataFrame(rows); d.to_csv(OUT2/'eval_open.csv',index=False,float_format='%.4g'); p=pd.DataFrame(PK); p['base']=p.cfg.map(base); p.to_csv(OUT2/'picks.csv',index=False,float_format='%.4g')
print('of',int(d['of'].iloc[0]),'first misses; per seed: first20 / wrong / first10; the rest is the mean over seeds'); o=[]
for b,x in d.groupby('base',sort=False): o.append(dict(rule=b,first20=x.first20.tolist(),first10=x.first10.tolist(),wrong=x.wrong.tolist(),wrong_pct=x['wrong%'].mean(),J=x.J.mean(),ind_miss20=x.ind_miss20.tolist(),ind_wrong=x.ind_wrong.tolist(),j95=x.j95.mean(),jmax=x.jmax.max(),top=x.top.mean(),switch=x.switch.mean(),D=x.D.mean(),byscore=x.byscore.mean()))
print(pd.DataFrame(o).round(3).to_string(index=False))
print('\npicks per phase, %, mean over seeds; old = b3 + b4 + avg, new = a0 + b1'); q=p.groupby(['base','phase'],sort=False)[['n']+NAMES].mean(); q['old']=q.avg+q.b3+q.b4; q['new']=q.a0+q.b1; print(q.round(0).astype(int).to_string())
print('\nagreement of the seeds and chance level')
for b,C in CB.items():
    if len(C)==3: sh=[np.bincount(x[live],minlength=6)/live.sum() for x in C]; Z=((0,1),(0,2),(1,2)); print(f'{b:38s} {np.mean([(C[i][live]==C[j][live]).mean() for i,j in Z]):.3f} {np.mean([(sh[i]*sh[j]).sum() for i,j in Z]):.3f}')
print('\nJ differences, mean over seeds, run-level bootstrap 95 %'); diff=lambda a,b:print(f'{a} - {b}: {boot(F[a],F[b])}')
P='R1-IQL-B'
for m in (' MASK',''):
    for x in ('','-c0.03'): diff(f'{P}{x} removed{m}',f'{P}{x} kept{m}')
    for k in ('kept','removed'):
        for l in LAMS: diff(f'{P}-c{l} {k}{m}',f'{P} {k}{m}')
for k in ('kept','removed'):
    for l in LAMS: diff(f'{P}-c{l}arm {k}',f'{P} {k}'); diff(f'{P}-c{l}arm {k}',f'{P}-c{l} {k}')
    diff(f'{P} {k}',f'R1-MC-B {k}'); diff(f'{P}-c0.03 {k}',f'R1-MC-B-c0.03 {k}'); diff(f'R2-IQL-B-c0.03 {k}',f'R2-IQL-B {k}'); diff(f'{P}-c0.03 {k}',f'GREEDY {k}')
for a in (f'{P} removed',f'{P}-c0.03 removed',f'{P} removed MASK',f'{P}-c0.03 removed MASK','R2-IQL-B removed','R2-IQL-B-c0.03 removed'):
    for b in ('RND removed','SUP5-B removed','LOS removed MASK','REF robot rule','a0'): diff(a,b)
