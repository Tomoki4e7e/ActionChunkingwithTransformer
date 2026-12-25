"""Every close that follows an empty close of the same gripper, in ALL robot runs with stored images (also staged ones and those before the joint_6 fix, marked), held >= 20 steps (~2 s)
or until the end of the run, touch not empty. -> out/candidates.csv, out/sheets/*.jpg (one row per candidate: first miss, opening, re-close -3, +5, +20, +40, end). Read-only on logs."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import sys; from pathlib import Path
R=Path(__file__).resolve().parents[2]; ME=Path(__file__).resolve().parent; sys.path[:0]=[str(R/'analysis/real_1224/regrasp')]
from table import *; import re; ME=Path(__file__).resolve().parent
A=pd.read_csv(R/'analysis/rl_data_audit/out/labels.csv',low_memory=False).set_index('run'); H=pd.read_csv(R/'analysis/real_1224/human_labels.csv'); hum=dict(zip('eval_m4r2bin_m4r2_trial_'+H.run,H.human)); V=pd.read_csv(R/'analysis/rl_data_audit/out/labels_v2.csv').set_index('run').outcome
rows=[]; tot=0
for p in sorted((R/'output/online').iterdir()):
    f=p/'inference.csv'
    if not f.is_file() or not (p/'inputs').is_dir(): continue
    c=[f'observed_{i}' for i in range(216)]
    try: S=pd.read_csv(f,usecols=c)[c].to_numpy()
    except Exception as e: print('skip',p.name,type(e).__name__); continue
    if len(S)<60: continue
    tot+=1
    for s in 'LR':
        q=closes(S,s); miss=None
        for n,(t,e,op,lab,nm,cs) in enumerate(q,1):
            if lab=='empty':
                miss=miss or (t,e); last=(t,e); continue
            if miss and lab in ('grasp','light') and e-t>=20: 
                m=A.loc[p.name] if p.name in A.index else None
                rows.append(dict(run=p.name,side=s,n=n,first_miss=miss[0],reopen=last[1],close=t,open=e,held=e-t,T=len(S),label=lab,norm=nm,cos=cs,human=hum.get(p.name,''),v2=V.get(p.name,''),j6=None if m is None else m.j6,staged=None if m is None else m.staged,execute=None if m is None else m.execute))
d=pd.DataFrame(rows); d.to_csv(ME/'out/candidates.csv',index=False,float_format='%.4g'); print(tot,'runs'); pd.set_option('display.width',250); pd.set_option('display.max_rows',500); print(d.to_string())
(ME/'out/sheets').mkdir(exist_ok=True)
for k in range(0,len(d),7):
    o=[]
    for i,r in list(d.iloc[k:k+7].iterrows()):
        im=[]
        for nme,t in (('miss+8',r.first_miss+8),('reopen',r.reopen+3),('close-3',r.close-3),('+8',r.close+8),('+20',r.close+20),('+40',r.close+40),('end-1',r.open-1)):
            t=int(min(t,r['T']-1)); x=cv2.imread(str(R/'output/online'/r.run/'inputs'/f'{t:06d}.png')); x=np.zeros((240,320,3),np.uint8) if x is None else x; cv2.putText(x,f'{i}{r.side} {nme} {t}',(4,14),0,.45,(0,255,255),1); im.append(x)
        o.append(np.hstack(im))
    cv2.imwrite(str(ME/f'out/sheets/{k//7:02d}.jpg'),np.vstack(o))
