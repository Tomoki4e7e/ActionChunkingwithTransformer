from train import *
Ps=[pseudo(f) for f in sorted((ME/'pseudo').glob('*closed.npz'))]; q=lambda x:' '.join('%.2f'%v for v in np.percentile(x,[10,50,90])); N='J+ M+ T+ meas expJ'.split()
for h in 'RL':
    a=np.concatenate([s['F'][s['c']+3:s['c']+10] for s in Ps if s['h']==h])
    m=c[(c.grp=='trial')&(c.n==1)&(c.miss==1)&(c.h==h)]; b=np.concatenate([seq(x.tag,h)['F'][x.close+3:min(x.close+10,x.end)] for x in m.itertuples()]); f=c[(c.grp=='trial')&(c.n==1)&(c.miss==0)&(c.h==h)]; g=np.concatenate([seq(x.tag,h)['F'][x.close+3:x.close+10] for x in f.itertuples()]); d=c[(c.grp=='demo_c')&(c.n==1)&(c.miss==0)&(c.h==h)]; e=np.concatenate([seq(x.tag,h)['F'][x.close+3:x.close+10] for x in d.itertuples()])
    for i,n in enumerate(N): print(h,n,'pseudo',q(a[:,i]),'| real miss',q(b[:,i]),'| real firm',q(g[:,i]),'| demo firm',q(e[:,i]))
