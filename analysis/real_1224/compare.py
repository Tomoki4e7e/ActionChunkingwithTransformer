"""Owner's labels against my blind ones; final edge height of every run (opening.py colour rule, median of the last 10 frames with a hit) -> out/compare.csv"""
import sys; from common import *; sys.path[:0]=[str(ROOT/'analysis/regrasp_attention')]
import cv2; from opening import opening
h=pd.read_csv(Path(__file__).parent/'human_labels.csv'); m=pd.read_csv(OUT/'merged.csv'); m['run']=m.run.str.replace('m4r2bin_m4r2_trial_',''); d=h.merge(m,on='run',validate='1:1'); assert len(d)==50
d['me']=d.outcome.map(dict(dressed='★',both_held='◎',right_only='○',left_only='△',fail='×')); F=[]
for r in d.itertuples():
    p=ONLINE/f'eval_m4r2bin_m4r2_trial_{r.run}/inputs'; g=lambda k: opening(cv2.imread(str(p/f'{k:06d}.png'))); a=g(0); L=[g(k) for k in range(r.T-10,r.T)]; L=[x for x in L if x is not None]
    lo=[(lambda o:9 if o is None else max(o[1],o[3]))(g(k)) for k in range(100,r.T,10)]
    F.append(dict(y0=np.nan if a is None else (a[1]+a[3])/2,yL=np.median([x[1] for x in L]) if L else np.nan,yR=np.median([x[3] for x in L]) if L else np.nan,found=len(L)))
d=pd.concat([d,pd.DataFrame(F)],axis=1); d['y1']=(d.yL+d.yR)/2; d.to_csv(OUT/'compare.csv',index=False)
print('same category',(d.human==d.me).sum(),'same completion',((d.human=='★')==(d.me=='★')).sum()); print(d[d.human!=d.me][['run','human','me','conf','note_y','T']].to_string())
print(d.groupby('human').y1.describe().round(1).to_string()); print(d.sort_values('y1')[['run','human','me','conf','y0','yL','yR','found']].round(1).to_string())
