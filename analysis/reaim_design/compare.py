"""Added after seeing slope / probe results: ④ and the heads on the same ruler (planned move of the hand against the measured offset, robot frames, lead <= 5) -> out/compare.txt"""
from common import *
L=[]
def pr(x): print(x); L.append(str(x))
D0=pd.read_csv(AUD/'distance.csv'); ID={s:D0[(D0.label=='grasp')&~D0.staged&(D0.side==s)][['ox','oy']].median().values for s in 'LR'}
a=pd.read_csv(OUT/'real_plan.csv'); a=a[(a.src=='robot')&a.lead.isin([1,5])]; I=np.array([ID[s] for s in a.side]); m4=pd.DataFrame(dict(model='④',ep=a.run,side=a.side,kind=a.kind,lead=a.lead,staged=a.staged,label=a.label,ax=a.px-a.hx,ay=a.py-a.hy,mx=a.ox+I[:,0]-a.hx,my=a.oy+I[:,1]-a.hy))
w=pd.concat([m4,pd.read_csv(OUT/'probe_robot.csv').query('lead<=5')[m4.columns]]).dropna(subset=['mx'])
def sl(g,ax,n=600):
    if g.ep.nunique()<6: return '-'
    f=lambda q:np.polyfit(q['m'+ax],q['a'+ax],1)[0]; G=[x for _,x in g.groupby('ep')]; r=np.random.default_rng(0); v=[f(pd.concat([G[i] for i in r.integers(0,len(G),len(G))])) for _ in range(n)]; return '%.2f [%.2f,%.2f]'%(f(g),*np.percentile(v,[2.5,97.5]))
sel={'natural first':lambda g:g[(g.kind=='first')&~g.staged],'staged first':lambda g:g[(g.kind=='first')&g.staged],'natural reopened':lambda g:g[(g.kind=='reopened')&~g.staged],'staged reopened':lambda g:g[(g.kind=='reopened')&g.staged]}
for n,f in sel.items():
    for s in 'LR':
        b=f(w[(w.side==s)]); q=b[b.model=='④']; pr(f'== {n} {s}: runs {q.ep.nunique()}, offset sd y {q.my.std():.1f} x {q.mx.std():.1f}')
        for m,g in b.groupby('model',sort=False): pr(f'   {m:20s} y {sl(g,"y")}  x {sl(g,"x")}')
pr('== frames with a large measured offset (>= 12 px): share where the planned move points to the needed side (cos > .5) and lands >= 3 px nearer; per run')
b=w[np.hypot(w.mx,w.my)>=12].copy(); b['cos']=(b.ax*b.mx+b.ay*b.my)/(np.hypot(b.ax,b.ay)*np.hypot(b.mx,b.my)+1e-9); b['gain']=np.hypot(b.mx,b.my)-np.hypot(b.mx-b.ax,b.my-b.ay)
for (s,m),g in b.groupby(['side','model'],sort=False): k=g.groupby('ep')[['cos','gain']].mean(); pr(f'   {s} {m:20s} runs {len(k)} cos>.5 {(k.cos>.5).sum()} nearer>=3px {(k.gain>=3).sum()} median gain {k.gain.median():+.1f} px')
(OUT/'compare.txt').write_text('\n'.join(L))
