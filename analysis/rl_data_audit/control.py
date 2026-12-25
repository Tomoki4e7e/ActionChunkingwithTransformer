"""Chance level for 'the best planned re-close is >= 3 px nearer to the target': the same plans scored against targets at the same distance in 36 other directions. Uses oracle.py outputs; writes out/control.txt"""
import sys; sys.argv=['x']
import io,contextlib
from oracle import *
def rate(H0,H,tgt):
    v=tgt-H0; r=[]
    for a in np.deg2rad(np.arange(0,360,10)):
        q=H0+np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])@v; r.append(np.hypot(*(H-q).T).min()<np.hypot(*v)-3)
    return r[0],np.mean(r[1:])
o=[]
for k,g in L.groupby(['run','side','n','src']):
    s=k[1]; sg=1 if s=='L' else -1; r=c[(c.run==k[0])&(c.side==s)&(c.n==k[2])].iloc[0]; h0=px(s,obs(k[0])[r.close]); im=cv2.imread(str(R/f'output/online/{k[0]}/inputs/{max(r.close-5,0):06d}.png')); e=opening(im); e=np.array(e[:2] if s=='L' else e[2:]); H=h0+np.c_[sg*g.dx,g.dy]; a,b=rate(h0,H,e+IDEAL[s]); o.append((*k,a,b,g.err0.iloc[0]))
o=pd.DataFrame(o,columns=['run','side','n','src','hit','chance','err0']); t=[f"robot misses n {len(o)}: best plan >= 3 px nearer {int(o.hit.sum())}, expected for a target in a random direction {o.chance.sum():.1f}", f"only misses with err0 >= 3 px (n {(o.err0>=3).sum()}): {int(o[o.err0>=3].hit.sum())} vs chance {o[o.err0>=3].chance.sum():.1f}"]
t+=[f"demo regrasps (joints): best plan nearer to the human pose than staying {(rr.best_deg<rr.human_deg).sum()}/{len(rr)}, plans before the hand opens {(rr.closed_best_deg<rr.human_deg).sum()}/{rr.closed_best_deg.notna().sum()}, by >= 30 % {(rr.best_deg<.7*rr.human_deg).sum()} and {(rr.closed_best_deg<.7*rr.human_deg).sum()}; episodes {rr.ep.nunique()}"]
print('\nCONTROL\n'+'\n'.join(t)); (OUT/'control.txt').write_text('\n'.join(t))
