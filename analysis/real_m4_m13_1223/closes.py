"""Every gripper close: touch label (hint only), reopening, displacement -> out/closes.csv. Label rule: reach_set_eval.contact_label."""
from common import *
import sys; sys.path.insert(0,str(ROOT/'src'))
from reach_set_eval import contact_label
PAT=np.load(ROOT/'log/tactile_empty_pattern/both.npz')
SIDES={'L':(slice(126,216),7,'left',slice(0,7)),'R':(slice(36,126),16,'right',slice(9,16))}
rows=[]
for p in runs():
    m=meta(p);S=pd.read_csv(p/'inference.csv',usecols=[f'observed_{i}' for i in range(216)]).to_numpy()
    for s,(tac,w,key,arm) in SIDES.items():
        C=S[:,tac]-S[:5,tac].mean(0);t,prev,n=1,None,0;W=S[:,w]
        thr=.010 if s=='L' else .025
        while t<len(S):
            if W[t]<.025 and W[t-1]>=.025:
                op=np.flatnonzero(W[t:]>.035);end=t+int(op[0]) if len(op) else len(S)
                a,b=min(t+8,end-5),min(end-2,t+23);lab=contact_label(C[a:b].mean(0),PAT[f'{key}_u']) if b-a>=3 and a>t else 'short'
                last=contact_label(C[max(t+3,end-15):end-3].mean(0),PAT[f'{key}_u']) if end-t>12 else '-'
                c=C[a:b].mean(0) if b>a else C[t];n+=1
                # touch state through the hold, 1 letter per s
                seq=''.join({'none':'.','empty':'e','light':'l','grasp':'G'}[contact_label(C[k:k+5].mean(0),PAT[f'{key}_u'])] for k in range(t+8,end-5,10))
                rows.append(dict(run=p.name[5:],model=m['model'],cfg=m['cfg'],pos=m['pos'],side=s,n=n,close=t,open=end if len(op) else -1,held=end-t,label=lab,last=last,
                  norm=np.linalg.norm(c),cos=c@PAT[f'{key}_u']/np.linalg.norm(c),width=1000*np.median(W[a:max(b,a+1)]),
                  moved=np.rad2deg(np.sqrt(((S[t,arm]-S[prev,arm])**2).mean())) if prev is not None else np.nan,T=len(S),seq=seq))
                prev,t=t,end
            t+=1
d=pd.DataFrame(rows);d.to_csv(OUT/'closes.csv',index=False,float_format='%.3f');pd.set_option('display.width',300,'display.max_rows',500,'display.max_colwidth',125)
print(d.drop(columns=['model','cfg','pos']).round(2).to_string())
