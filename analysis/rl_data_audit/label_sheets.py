"""Blind contact sheets for outcome labels (README "Labels v2"). Tiles: steps 0,30,..,600, then every 60, plus the last frame. No run name, step number, gripper state or touch on the sheet.
  python label_sheets.py batch <b>        b=1: 20 random human-labelled runs + 10 random unlabelled, b=2: the other unlabelled; ids shuffled -> out/label_sheets/<id>.jpg, key in out/label_key.csv (not to be read before judging)
  python label_sheets.py zoom <id> <a> <b>   20 frames between the fractions a..b of the run -> out/label_sheets/<id>_zoom.jpg
  python label_sheets.py ref <run>        sheet of a 12-23 run with a known label (used to write the definitions)"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys; from pathlib import Path
import numpy as np,pandas as pd,cv2; cv2.setNumThreads(1)
ME=Path(__file__).resolve().parent; ON=ME.parents[1]/'output/online'; OUT=ME/'out/label_sheets'; OUT.mkdir(exist_ok=True); KEY=ME/'out/label_key.csv'
def sheet(run,ks,f,ident):
    t=[]
    for i,k in enumerate(ks):
        im=cv2.imread(str(ON/run/'inputs'/f'{k:06d}.png')); cv2.putText(im,str(i),(3,14),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,255,255),1); t.append(im)
    while len(t)%5: t.append(np.zeros_like(t[0]))
    a=np.vstack([np.hstack(t[i:i+5]) for i in range(0,len(t),5)]); cv2.imwrite(str(f),a,[1,88])
def grid(T): return sorted({*range(0,min(T,601),30),*range(660,T,60),T-1})
if __name__=='__main__':
    m=sys.argv[1]; l=pd.read_csv(ME/'out/labels.csv'); l=l[l.j6&~l.staged].set_index('run')
    if m=='batch':
        rng=np.random.default_rng(20261224); h=sorted(l.index[l.label_src=='human']); n=sorted(l.index[l.label_src=='none']); hv=list(rng.choice(h,20,replace=False)); n=list(rng.permutation(n))
        b1=list(rng.permutation(hv+n[:10])); b2=list(rng.permutation(n[10:])); ids=[f'A{i+1:02d}' for i in range(len(b1))]+[f'B{i+1:02d}' for i in range(len(b2))]
        pd.DataFrame(dict(id=ids,run=b1+b2)).to_csv(KEY,index=False)
        for i,r in zip(ids,b1+b2):
            if i[0]==('A' if sys.argv[2]=='1' else 'B'): sheet(r,grid(int(l.steps[r])),OUT/f'{i}.jpg',i)
    elif m=='zoom':
        r=pd.read_csv(KEY).set_index('id').run[sys.argv[2]]; T=int(l.steps[r]); ks=np.unique(np.linspace(float(sys.argv[3])*(T-1),float(sys.argv[4])*(T-1),20).round().astype(int)); sheet(r,ks,OUT/f'{sys.argv[2]}_zoom.jpg','')
    else: sheet(sys.argv[2],grid(int(l.steps[sys.argv[2]])),OUT/f'ref_{sys.argv[2]}.jpg','')
