"""Probe (not proof): which input makes the NEWEST plan aim higher after a miss? For every run with a re-close: plans at the last 9 steps before each re-close, gripper open (every 3rd step).
One input is replaced by its value from the steps just before the first close (t0-3); and the reverse, one after-miss input put into the before-miss situation. Outcome: hand position at the plan's own close
(first right width < 25 mm, else step 15), mm from the first miss. -> out/probe.txt"""
from common import *; sys.path[:0]=[str(R/'src')]
import cv2; cv2.setNumThreads(2)
from regrasp_reach_eval import Planner; from replay import CK
PL=Planner(CK,'cuda:0'); c=[f'observed_{i}' for i in range(216)]
G={'right arm joints':list(range(9,16)),'left arm joints':list(range(0,7)),'torques':list(range(18,36)),'touch right':list(range(36,126)),'touch left':list(range(126,216)),'picture':'im','all joints':list(range(0,18)),'everything but the right arm joints':'inv','all':'all'}
rows=[]; jn=[]
def out(ch,m0): j=np.flatnonzero(ch[:,16]<.025); return pos(ch[j[0] if len(j) else 15,RA])[0]-m0
for r,i in runs().items():
    q=i['closes']
    if len(q)<2: continue
    p=R/'output/online'/r; d=pd.read_csv(p/'inference.csv',usecols=c+['step']); S=d[c].to_numpy(); t0=i['t0']; m0=pos(S[t0,RA])[0]; im=lambda t: cv2.cvtColor(cv2.imread(str(p/'inputs'/f'{int(d.step[t]):06d}.png')),cv2.COLOR_BGR2RGB); b,ib=S[t0-3],im(t0-3); st=[]; ims=[]; key=[]
    def mix(x,ix,y,iy,g):      # x with group g taken from y
        s=x.copy(); k=ix
        if g=='im': k=iy
        elif g=='all': s=y.copy(); k=iy
        elif g=='inv': s=y.copy(); s[RA]=x[RA]; k=iy
        else: s[g]=y[g]
        return s,k
    ts=[t for a in q[1:] for t in range(max(a[0]-9,0),a[0]-2,3) if S[t,16]>.035][:60]
    for t in ts:
        a,ia=S[t],im(t); st.append(a); ims.append(ia); key.append(('after','original',t))
        for n,g in G.items():
            s,k=mix(a,ia,b,ib,g); st.append(s); ims.append(k); key.append(('after','<- before: '+n,t)); s,k=mix(b,ib,a,ia,g); st.append(s); ims.append(k); key.append(('before','<- after: '+n,t))
    ch=np.concatenate([PL([s.astype(np.float32) for s in st[a:a+64]],ims[a:a+64]) for a in range(0,len(st),64)])
    for (w,n,t),h in zip(key,ch): rows.append(dict(run=r,group=i['group'],base=w,what=n,t=t,x=out(h,m0),hand=pos(S[t,RA])[0]-m0,hb=pos(b[RA])[0]-m0))
    t1=i['t1']; J=np.array([(pos(S[t0,RA]+np.eye(7)[k]*.01)[0]-pos(S[t0,RA]-np.eye(7)[k]*.01)[0])/.02 for k in range(7)]); dq=S[t1,RA]-S[t0,RA]; jn.append(dict(run=r,group=i['group'],**{f'mm{k+1}':J[k]*dq[k] for k in range(7)},**{f'deg{k+1}':np.rad2deg(dq[k]) for k in range(7)}))
P=pd.DataFrame(rows); P.to_csv(ME/'out/probe.csv',index=False,float_format='%.4g'); N=pd.DataFrame(jn); o=[]
for g in ('failed','regrasped'):
    x=P[P.group==g].groupby(['run','base','what'])[['x','hand','hb']].mean().reset_index(); w=x.pivot(index='run',columns=['base','what'],values='x'); a=w[('after','original')]; b=w[('after','<- before: all')]; h=x[x.what=='original']
    o.append(f'\n== {g} (n {len(w)}): hand now {ci(h.hand)}, hand before the first close {ci(h.hb)}; planned close: after-miss inputs {ci(a)}, before-miss inputs {ci(b)}, difference {ci(a-b)}')
    for n in G: 
        if n!='all': o.append(f'  {n:36s} after-miss with it put back to before: {ci(w[("after","<- before: "+n)]-a)} | before-miss with the after-miss value: {ci(w[("before","<- after: "+n)]-b)}')
    y=N[N.group==g]; o.append('  joints, first miss -> last re-close, contribution to "up the leg" mm (deg): '+', '.join(f'j{k} {y[f"mm{k}"].mean():+.1f} ({y[f"deg{k}"].mean():+.1f})' for k in range(1,8)))
t='\n'.join(o); print(t); (ME/'out/probe.txt').write_text(t+'\n')
