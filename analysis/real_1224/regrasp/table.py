"""One row per right-hand (and left-hand) close: hand position (forward kinematics, torso frame, mm; only differences are used), wrist direction, picture, touch, torque, state of the other hand.
Sources: 12-24 (50 runs), earlier natural executed runs after the joint_6 fix (rl_data_audit), demos. -> attempts.csv     Read-only on logs."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import sys; from pathlib import Path
R=Path(__file__).resolve().parents[3]; ME=Path(__file__).resolve().parent; sys.path[:0]=[str(R/'analysis/miss_cause'),str(R/'analysis/regrasp_attention'),str(R/'analysis/rl_data_audit'),str(R/'src')]
import numpy as np,pandas as pd,cv2; cv2.setNumThreads(2)
from geometry import FK; from distance import px; from opening import opening; from reach_set_eval import contact_label; from regrasp_reach_eval import demo_episodes
fk=FK('v5'); PAT=np.load(R/'log/tactile_empty_pattern/both.npz'); ARM={'L':slice(0,7),'R':slice(9,16)}; W={'L':7,'R':16}; TAC={'L':slice(126,216),'R':slice(36,126)}; TQ={'L':slice(18,25),'R':slice(27,34)}; KEY={'L':'left','R':'right'}; rows=[]
def closes(S,s):
    w=S[:,W[s]]; C=S[:,TAC[s]]-S[:5,TAC[s]].mean(0); t=1; out=[]
    while t<len(S):
        if w[t]<.025<=w[t-1]:
            o=np.flatnonzero(w[t:]>.035); e=t+int(o[0]) if len(o) else len(S); a,b=min(t+8,e-5),min(e-2,t+23); lab=contact_label(C[a:b].mean(0),PAT[KEY[s]+'_u']) if b-a>=3 and a>t else 'short'
            c=C[a:b].mean(0) if b>a else C[t]; out.append((t,e,bool(len(o)),lab,np.linalg.norm(c),c@PAT[KEY[s]+'_u']/max(np.linalg.norm(c),1))); t=e
        t+=1
    return out
def add(src,name,pos,S,img,done):
    S=S.astype(float); q={s:closes(S,s) for s in 'LR'}
    for s in 'LR':
        x=np.array([]); o_='R' if s=='L' else 'L'; P0=None; prev=None
        for n,(t,e,op,lab,nm,cs) in enumerate(q[s],1):
            B=fk.base(s,S[t,ARM[s]])[0]; p=1000*(B[:3,:3]@np.array([.181,0,-.04])+B[:3,3]); d=B[:3,0]; h=px(s,S[t]); im=img(max(t-5,0)); o=opening(im); C=S[:,TAC[s]]-S[:5,TAC[s]].mean(0)
            ob=[c for c in q[o_] if c[0]<=t<c[1]]; last=[c for c in q[o_] if c[0]<=t]
            r=dict(src=src,run=name,pos=pos,side=s,n=n,close=t,open=e,opened=op,held=e-t,T=len(S),label=lab,norm=nm,cos=cs,px_=p[0],py_=p[1],pz_=p[2],ax=d[0],ay=d[1],az=d[2],hx=h[0],hy=h[1],since=t-prev[1] if prev else np.nan,
              other_closed=bool(ob),other_label=ob[-1][3] if ob else 'open',other_n=len(last),other_reclosed=bool(prev and any(prev[0]<c[0]<=t for c in q[o_])),pre=np.linalg.norm(C[max(t-4,0):t].mean(0)) if t>4 else np.nan,tq=np.linalg.norm(S[max(t-5,0):t,TQ[s]].mean(0)) if t else np.nan,
              tq6=S[max(t-5,0):t,TQ[s]][:,5].mean(),speed=np.rad2deg(np.sqrt(((S[t,ARM[s]]-S[max(t-5,0),ARM[s]])**2).mean())))
            if o is not None: r.update(oxl=o[0],oyl=o[1],oxr=o[2],oyr=o[3],owidth=o[2]-o[0],otilt=o[3]-o[1])
            for i in range(7): r[f'j{i+1}']=np.rad2deg(S[t,ARM[s]][i])
            if prev is not None: B1=S[prev[1]-1:t+1]; X=1000*fk.point(s,B1[::3,ARM[s]]); r['back']=np.linalg.norm(X-X[0],axis=1).max()
            rows.append(r); prev=(t,e)
if __name__=='__main__':
    H=pd.read_csv(ME.parent/'human_labels.csv'); H['r']='eval_m4r2bin_m4r2_trial_'+H.run; hum=dict(zip(H.r,H.human)); L=pd.read_csv(R/'analysis/rl_data_audit/out/labels.csv',low_memory=False); L=L[L.j6&~L.staged&(L.execute.astype(str)=='True')&(L.steps>=200)]
    V=pd.read_csv(R/'analysis/rl_data_audit/out/labels_v2.csv').set_index('run').outcome
    for src,rs in (('1224',H.r.tolist()),('old',[r for r in L.run if r not in set(H.r)])):
        for r in rs:
            p=R/'output/online'/r; f=p/'inference.csv'; S=pd.read_csv(f,usecols=[f'observed_{i}' for i in range(216)])[[f'observed_{i}' for i in range(216)]].to_numpy()
            add(src,r,float(__import__('re').search(r'_([0-9.]+)cm',r).group(1)),S,lambda t,p=p: cv2.imread(str(p/'inputs'/f'{t:06d}.png')),None)
    for sp in ('train','test','eval'):
        for e in demo_episodes(R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb',sp): add('demo_'+sp,e['name'],e['pos'],np.asarray(e['S']),lambda t,e=e: cv2.cvtColor(np.asarray(e['img'](t)),cv2.COLOR_RGB2BGR),None)
    d=pd.DataFrame(rows); d['human']=d.run.map(hum); d['v2']=d.run.map(V); d.to_csv(ME/'attempts.csv',index=False,float_format='%.5g'); print(d.groupby(['src','side','label']).size().unstack(fill_value=0)); print(d.groupby('src').run.nunique())
