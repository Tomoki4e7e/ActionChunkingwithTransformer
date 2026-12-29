import numpy as np
from data import am,sd,A,H
OLD=np.exp(.01*A)
def rule(s):
    C,ok,S,h=s['C'],s['ok'].copy(),s['S'],s['h']; ok[:,0]=True; i=H[h][7]; T=len(C); wh=np.zeros((T,50)); wa=np.zeros((T,50)); closed=frm=None
    for t in range(T):
        a=A[ok[t]]; q=t-a; w=OLD[a]/OLD[a].sum(); hand=arm=w
        if S[t,i]>=.025: closed=None
        else:
            closed=t if closed is None else closed; rec=q>=closed+3
            if rec.sum()>=3:
                n=np.exp(-1.*a)[rec]
                if n@C[t,a[rec],7]/n.sum()*sd[i]+am[i]>.035: x,dr,go=frm or (-1,-1,-1); frm=(t-2,t,x if t-dr>=10 else go)
        if frm and not (q>=frm[0]).all(): x,dr,go=frm; f=max(0.,1-(t-dr)/10); hand=w*(q>=x); arm=w*np.where(q>=x,1.,f*(q>=go))
        wh[t,a]=hand/hand.sum(); wa[t,a]=arm/arm.sum()
    return wh,wa
