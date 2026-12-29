"""D: does the fused progress react to missing touch, and do progress-from-joints and progress-from-touch disagree on a miss?"""
from prog import *
a,b=split(); D=[(n,S,c[1]) for n,S,c in a if c[0]]; H=[(n,S,c[1]) for n,S,c in b if c[0]]; T=G['touch']; TQ=G['armtq']+G['griptq']
class PD(P):      # whole groups hidden at random in training
    def forward(s,x):
        if s.training:
            x=x.clone(); k=torch.rand(len(x),3,device=x.device)<.4; k[k.all(1)]=False
            for i,g in enumerate((slice(0,18),slice(18,36),slice(36,216))): x[:,g]=x[:,g]*(~k[:,i:i+1])
        return super().forward(x)
order=list(range(216)); SET={'fused':(P,order),'fused, inputs hidden in training':(PD,order),'arm+width':(P,G['arm']+G['width']),'arm only':(P,G['arm']),'torque':(P,TQ),'touch':(P,T)}
X=np.concatenate([prep(S) for _,S,_ in D]); Y=np.concatenate([label(S,q) for _,S,q in D])[:,None]*3; N={k:[fit(lambda:C(len(c)),X[:,c],Y,seed=s,loss='l1') for s in range(3)] for k,(C,c) in SET.items()}
f=lambda k,x:run(N[k],x[:,SET[k][1]])[:,0]/3; pr=[]; say=lambda *s:(print(*s),pr.append(' '.join(map(str,s))))
say('unseen demos, right hand 5..15 steps after a real grasp; right touch replaced by its value 5 steps before the close')
for k in ('fused','fused, inputs hidden in training','touch'):
    v=[]
    for _,S,q in H:
        c=q['R'][0][0]; x=prep(S); j=slice(c+5,min(c+16,len(x))); z=x.copy(); z[j,TC['R']]=x[c-5,TC['R']]; v.append((f(k,x)[c-5],f(k,x)[j].mean(),f(k,z)[j].mean()))
    v=np.array(v); say(f'  {k:34s} before {np.median(v[:,0]):.3f}, after {np.median(v[:,1]):.3f}, after without contact {np.median(v[:,2]):.3f}; drop by missing touch median {np.median(v[:,1]-v[:,2]):.3f}')
cl=pd.read_csv(A/'plan_touch_gap/out/closes.csv'); cl=cl[(cl.n==1)&cl.miss.notna()&cl.grp.isin(['trial','other'])&(cl.h=='R')]; cols=[f'observed_{i}' for i in range(216)]; rng=np.random.default_rng(0)
V={t:(lambda x:{k:f(k,x) for k in SET})(prep(pd.read_csv(R/'output/online'/t.split('__')[1]/'inference.csv',usecols=cols)[cols].to_numpy())) for t in cl.tag.unique()}
SIG={'fused (low = miss)':lambda v:-v['fused'],'fused hidden (low = miss)':lambda v:-v['fused, inputs hidden in training'],'touch (low = miss)':lambda v:-v['touch'],'arm+width minus touch':lambda v:v['arm+width']-v['touch'],'arm only minus touch':lambda v:v['arm only']-v['touch'],'torque minus touch':lambda v:v['torque']-v['touch']}
for g,q in cl.groupby('grp'):
    m=q.miss.to_numpy(); say(f'\n{g}: right first closes, miss {(m==1).sum()}, firm {(m==0).sum()}; median progress before(-10..0) / after(+5..+15)')
    for k in SET: say(f'  {k:34s}'+'  '.join(f"{w}: {np.median([V[t.tag][k][max(t.close-10,0):t.close].mean() for t in q[q.miss==z].itertuples()]):.2f} -> {np.median([V[t.tag][k][t.close+5:min(t.close+16,t.end)].mean() for t in q[q.miss==z].itertuples() if t.end-t.close>6]):.2f}" for w,z in (('miss',1),('firm',0))))
    for k,s in SIG.items():
        win=[s(V[t.tag])[t.close+3:min(t.close+10,t.end)] for t in q.itertuples()]; pre=[s(V[t.tag])[max(t.close-10,0):t.close] for t in q.itertuples()]; w=np.array([x.mean() if len(x) else np.nan for x in win])
        z=lambda i:(auc(w[i][m[i]==1],w[i][m[i]==0]),auc(np.concatenate([win[j] for j in i if m[j]==1]+[[]]),np.concatenate([pre[j] for j in i]))); p=z(np.arange(len(q))); bb=np.nanpercentile([z(rng.integers(0,len(q),len(q))) for _ in range(300)],[2.5,97.5],0); say(f'  AUC {k:28s} miss v firm {p[0]:.2f} [{bb[0][0]:.2f},{bb[1][0]:.2f}], miss v before close {p[1]:.2f} [{bb[0][1]:.2f},{bb[1][1]:.2f}]')
(ME/'out/d.txt').write_text('\n'.join(pr))
