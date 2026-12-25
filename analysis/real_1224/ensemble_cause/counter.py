"""What if part of the plans were left out? 19 runs with a re-close (8 failed, 11 regrasped).
OPEN LOOP: the recorded plans, other weights: command position at every recorded re-close. The hand would have been elsewhere, so this is only the one-step effect.
JOINT LOOP: from the first miss on only the right-arm joints of the state are simulated (= last command + the run's mean measured-minus-command offset); pictures, touch, torque, gripper widths and the left arm stay
as recorded. So the picture still shows the hand where it really was. Until the last re-close or 200 steps. -> out/counter.txt, out/joint_loop.csv"""
from common import *; sys.path[:0]=[str(R/'src')]
import cv2; cv2.setNumThreads(2)
from regrasp_reach_eval import Planner; from replay import CK
RU={r:i for r,i in runs().items() if len(i['closes'])>1}; V=['actual','newest only','last 10','newest-heavy k=.1','without plans from before the 1st close','without plans made while closed','without plans from before the current close']
A=np.arange(50); PL=Planner(CK,'cuda:0'); c=[f'observed_{i}' for i in range(216)]
def wt(v,W,t,made,lastc):
    a=A[:t+1]; mk=made[t-a]; base=np.zeros(50); base[:len(a)]=np.exp(-.01*(len(a)-1-a))
    if v==0: w=W[t].astype(float).copy()
    elif v==1: w=(A==0)*1.
    elif v==2: w=base*(A<10)
    elif v==3: w=np.exp(-.1*A)*(base>0)
    else:
        w=W[t].astype(float).copy(); ok=np.zeros(50,bool); ok[:len(a)]=(mk!=0) if v==4 else (mk!=1) if v==5 else (t-a>=lastc); w=w*ok if t>=lastc else w
    return w/w.sum() if w.sum()>1e-9 else (A==0)*1.
D=[]
for r,i in RU.items():
    z=np.load(ME/f'out/{r}.npz'); T=len(z['S']); made=np.full(T,2); made[:i['t0']]=0; lc=np.full(T,10**9)
    for a,b,_ in i['closes']: made[a:min(b,T)]=1; lc[a:]=a
    end=min(i['t1'],i['t0']+200); p=R/'output/online'/r; d=pd.read_csv(p/'inference.csv',usecols=c+['step']); S=d[c].to_numpy(); t0=i['t0']
    img={t:cv2.cvtColor(cv2.imread(str(p/'inputs'/f'{int(d.step[t]):06d}.png')),cv2.COLOR_BGR2RGB) for t in range(t0,end+1)}; off=np.mean(S[t0+1:end+1,RA]-z['cmd'][t0:end],0)
    D.append(dict(r=r,i=i,C=z['C'][...,RA].astype(float),W=z['W'],S=S,made=made,lc=lc,end=end,img=img,off=off,cmd=z['cmd'],m0=pos(S[t0,RA])[0]))
o=[]; rows=[]; one=[]
for d in D:      # open loop
    for v in range(len(V)):
        pr=None
        for t in range(d['i']['t0'],d['end']+1):
            w=wt(v,d['W'],t,d['made'],d['lc'][t]); g=np.flatnonzero(w); q=w[g]@d['C'][t-g,g]; j=0 if pr is None else np.rad2deg(np.abs(q-pr)).max(); pr=q
            one.append(dict(run=d['r'],group=d['i']['group'],v=v,t=t,x=pos(q)[0]-d['m0'],jump=j,rc=any(t==k[0] for k in d['i']['closes'][1:]),n=sum(t>=k[0] for k in d['i']['closes'])))
one=pd.DataFrame(one)
# joint loop, all runs and variants in lock step
sim=[dict(d=d,v=v,H={t:d['C'][t] for t in range(max(0,d['i']['t0']-49),d['i']['t0'])},q=d['S'][d['i']['t0'],RA].copy(),last=None) for d in D for v in range(len(V))]
for k in range(201):
    act=[s for s in sim if s['d']['i']['t0']+k<=s['d']['end']]
    if not act: break
    st=[]; im=[]
    for s in act: x=s['d']['S'][s['d']['i']['t0']+k].copy(); x[RA]=s['q']; st.append(x.astype(np.float32)); im.append(s['d']['img'][s['d']['i']['t0']+k])
    ch=np.concatenate([PL(st[a:a+64],im[a:a+64])[...,RA] for a in range(0,len(st),64)])
    for s,h in zip(act,ch):
        d=s['d']; t=d['i']['t0']+k; s['H'][t]=h; w=wt(s['v'],d['W'],t,d['made'],d['lc'][t]); g=np.flatnonzero(w); u=sum(w[a]*s['H'][t-a][a] for a in g); j=0 if s['last'] is None else np.rad2deg(np.abs(u-s['last'])).max(); s['last']=u
        rows.append(dict(run=d['r'],group=d['i']['group'],v=s['v'],t=t,x=pos(s['q'])[0]-d['m0'],rec=pos(d['S'][t,RA])[0]-d['m0'],jump=j,rc=any(t==c_[0] for c_ in d['i']['closes'][1:]),n=sum(t>=c_[0] for c_ in d['i']['closes']))); s['q']=u+d['off']
J=pd.DataFrame(rows); J.to_csv(ME/'out/joint_loop.csv',index=False,float_format='%.4g'); one.to_csv(ME/'out/open_loop.csv',index=False,float_format='%.4g')
for nm,X in (('OPEN LOOP (command)',one),('JOINT LOOP (hand)',J)):
    for G in ('failed','regrasped'):
        y=X[(X.group==G)&X.rc]; o.append(f'\n{nm}, {G}: position at the first re-close / mean of all re-closes / last re-close (up to 200 steps), mm from the first miss; largest step deg (99 %)'+(f'; recorded hand {ci(y[(y.v==0)&(y.n==2)].groupby("run").rec.mean())} / {ci(y[y.v==0].groupby("run").rec.mean())} / {ci(y[y.v==0].groupby("run").rec.last())}' if 'rec' in y else ''))
        b=y[y.v==0].groupby('run').x.mean()
        for v,n in enumerate(V):
            h=y[y.v==v]; a=h.groupby('run').x.mean(); o.append(f'  {n:45s} {ci(h[h.n==2].groupby("run").x.mean())} / {ci(a)} / {ci(h.groupby("run").x.last())}; change of the mean against "actual" {ci(a-b)}; step {np.percentile(X[(X.group==G)&(X.v==v)].jump,99):.1f}')
t='\n'.join(o); print(t); (ME/'out/counter.txt').write_text(t+'\n')
