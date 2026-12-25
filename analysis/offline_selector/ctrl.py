"""positive control SIZE: rank correlation over the 6 candidates of Q with the true size of the arm move; and response to scaling the logged segment"""
from eval_open import *
import torch; from live import Models; from train import D
M=Models(); fo=ix['fold']; ju=ix['judge']; L=np.concatenate([np.linalg.norm(np.nan_to_num(e['cand'][:,:,:14]),axis=2) for e in eps]); m=nat&(ph!='start')&cok.all(1); rk=lambda a:a.argsort(-1).argsort(-1)
for c_ in ('SIZE-IQL-A','SIZE-MC-A','SIZE-IQL-A-low','SIZE-MC-A-low'):
    q=np.load(SD/f'{c_}.npz')['q']; o={}
    for n,mm in (('natural',m),('④ runs',m&m4)): o[n]=[round(float(np.mean([np.corrcoef(a,b)[0,1] for a,b in zip(rk(q[s][mm][::5]),rk(L[mm][::5]))])),2) for s in range(3)]; o[n+' best picked']=[round(float((q[s][mm].argmax(1)==L[mm].argmax(1)).mean()),2) for s in range(3)]
    r=[]
    for i,e in enumerate(eps):
        if fo[i]<0: continue
        k=int(ju[i]); t=np.arange(60,e['T']-10,10)
        if not len(t): continue
        x=torch.as_tensor(M.feat[k](e['S'],e['F'],e['F0'],'A')[t],device=D); v=[]
        for g in (.5,1,1.5,2):
            A=e['act'][t].copy(); A[:,:42]*=g; Q,_,lw=M.net(c_,k*3)
            with torch.no_grad(): z=torch.cat([x,torch.as_tensor(low(A) if lw else np.concatenate([np.clip((A[:,:42]-M.am)/M.asd,-8,8),A[:,42:]*2-1],1).astype(np.float32),device=D)],1)[None]; v.append(torch.stack([n(z)[0,:,0] for n in Q]).amin(0).cpu().numpy())
        r.append(np.stack(v,1))
    r=np.concatenate(r); print(c_,o,'| Q when the logged arm move is scaled .5/1/1.5/2, median change from x1',np.median(r-r[:,1:2],0).round(2),'true reward change',np.round(np.median(np.concatenate([np.linalg.norm(e['act'][60:-10,:14],axis=1) for i,e in enumerate(eps) if fo[i]>=0]))*np.array([-.5,0,.5,1]),2))
