from sim import *
D=pd.read_csv(ME/'out/sim.csv'); RU=runs(); D['pos']=D.run.str.extract(r'_([0-9.]+)cm').astype(float); o=[]; N=lambda k:'today' if k<0 else f'K {k:g}'
s=D[(D.scene=='start')]; e=s[s.end].set_index(['run','K']); l=s[s.cl].set_index(['run','K'])
o.append('START -> first right close: hand at the recorded close, minus the simulated "today" (mm; x up the leg, y sideways, z height), median | by position x | left x at the left close | rec minus sim today x '+f"{(e.xs(-1.,level='K').rec_rx-e.xs(-1.,level='K').rx).median():+.1f}")
for k in sorted(D.K.unique()):
    a,b=e.xs(k,level='K'),e.xs(-1.,level='K'); x=a.rx-b.rx; la,lb=l.xs(k,level='K'),l.xs(-1.,level='K'); o.append(f'  {N(k):7s} x {x.median():+.1f} y {(a.ry-b.ry).median():+.1f} z {(a.rz-b.rz).median():+.1f} | '+' '.join(f'{p_:g}cm {x[b.pos==p_].median():+.1f}' for p_ in (5,7.5,10,12.5,15))+f' | left x {(la.lx-lb.lx).median():+.1f}, worst position {max(((la.lx-lb.lx)[lb.pos==p_].median() for p_ in (5,7.5,10,12.5,15)),key=abs):+.1f} | jump 99.9% {np.percentile(s[s.K==k].jump,99.9):.2f} max {s[s.K==k].jump.max():.2f}')
m=D[D.scene=='miss']
for G in('failed','regrasped'):
    g=m[m.run.map(lambda r:RU[r]['group']==G)]; o.append(f'MISS, {G}: rise at the reopening / at the next close, mm from the first miss; recorded {ci(g[(g.K==-1)&g.open].groupby("run").rec_rx.first()-g[(g.K==-1)].groupby("run").rec_rx.first())} / {ci(g[(g.K==-1)].groupby("run").rec_rx.last()-g[(g.K==-1)].groupby("run").rec_rx.first())}')
    for k in sorted(D.K.unique()):
        h=g[g.K==k]; x0=h.groupby('run').rx.first(); r=h[(h.t>0)&h.open].groupby('run').rx.first()-x0; f=h.groupby('run').rx.last()-x0; o.append(f'  {N(k):7s} {ci(r)} / {ci(f)}; highest {ci(h.groupby("run").rx.max()-x0)}; jump 99.9% {np.percentile(h.jump,99.9):.2f} max {h.jump.max():.2f}')
g=D[D.scene=='grasp']; o.append('TRUE GRASP: up the leg within 2.5 s / 5 s, right hand; left hand 5 s; recorded '+f"{ci(g[(g.K==-1)&(g.t==25)].set_index('run').rec_rx-g[(g.K==-1)&(g.t==0)].set_index('run').rec_rx)} / {ci(g[(g.K==-1)].groupby('run').rec_rx.last()-g[(g.K==-1)].groupby('run').rec_rx.first())}")
for k in sorted(D.K.unique()):
    h=g[g.K==k]; x0=h.groupby('run').rx.first(); f=h.groupby('run').rx.last()-x0; o.append(f"  {N(k):7s} {ci(h[h.t==25].set_index('run').rx-x0)} / {ci(f)}; left {ci(h.groupby('run').lx.last()-h.groupby('run').lx.first())}; by position "+' '.join(f'{p_:g}cm {f[f.index.str.contains(f"_{p_:g}cm")].mean():+.0f}' for p_ in (5,7.5,10,12.5,15))+f'; jump 99.9% {np.percentile(h.jump,99.9):.2f} max {h.jump.max():.2f}')
t='\n'.join(o); print(t); (ME/'out/sim.txt').write_text(t+'\n')
