"""checks of train_v2 / v2: lam 0 = train.returns; H-step identity; own-successor cost; nothing in the coherence state is nan"""
from v2 import *
import train_v2 as t2, train as T
eps=load(); e=[e for e in eps if 'm4bin' in e['name']][0]; a=t2.creturns(e,'R1',0.,False); b=T.returns(e,'R1'); print('lam 0 vs train.returns, max diff',[float(np.abs(x.astype(float)-y).max()) for x,y in zip(a[:4],b)])
for e in [e for e in eps if e['real']][::40]:
    G,Rn,d,ok,c=t2.creturns(e,'R1',.03,False); end=min(e['R1'][1],e['T']-1); i=np.arange(0,end-12); print(e['name'],'H-step identity, max diff',float(np.abs(Rn[i]+.99**5*(G[i+5]-c[i+5])-G[i]).max()))
e=[e for e in eps if 'm4bin' in e['name']][0]; u,D=logged(e); x=pairD(e['K'])[:,0,0]; print('④ plain run: arm cost logged vs avg -> avg, max diff',np.abs(D[60:,1]-x[60:,1]).max(),'| largest logged costs, 18 outputs',np.sort(D[60:,0])[-5:].round(2)); print('nan in u or D:',sum(np.isnan(logged(e)[0]).sum()+np.isnan(logged(e)[1]).sum() for e in eps))
