"""Blind sheets (scheme of ../rl_data_audit/label_sheets.py, definitions "Labels v2"): shuffled ids, no run name, step, gripper or touch. Tiles: steps 0,30,..,600, then every 60, last; picture rows 0-190.
sheets.py all | sheets.py zoom <id> <a> <b> (20 frames between the fractions)      key: out/label_key.csv, not read before judging"""
from common import *
import sys,cv2; cv2.setNumThreads(1); S=OUT/'sheets'; S.mkdir(exist_ok=True); KEY=OUT/'label_key.csv'
def sheet(run,ks,f):
    t=[]
    for i,k in enumerate(ks):
        im=cv2.imread(str(ONLINE/run/'inputs'/f'{k:06d}.png'))[:190].copy(); im=cv2.convertScaleAbs(im,alpha=1.3,beta=8); cv2.putText(im,str(i),(3,14),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,255,255),1); t.append(im)
    while len(t)%5: t.append(np.zeros_like(t[0]))
    cv2.imwrite(str(f),np.vstack([np.hstack(t[i:i+5]) for i in range(0,len(t),5)]),[1,88])
grid=lambda T: sorted({*range(0,min(T,601),30),*range(660,T,60),T-1})
n=lambda r: len(pd.read_csv(ONLINE/r/'inference.csv',usecols=['step']))
if sys.argv[1]=='all':
    R=[p.name for p in runs()]; R=list(np.random.default_rng(1224).permutation(R)); pd.DataFrame(dict(id=[f'C{i+1:02d}' for i in range(len(R))],run=R)).to_csv(KEY,index=False)
    for i,r in enumerate(R): sheet(r,grid(n(r)),S/f'C{i+1:02d}.jpg')
else:
    r=pd.read_csv(KEY).set_index('id').run[sys.argv[2]]; sheet(r,np.unique(np.linspace(float(sys.argv[3])*(n(r)-1),float(sys.argv[4])*(n(r)-1),20).round().astype(int)),S/f'{sys.argv[2]}_zoom_{sys.argv[3]}_{sys.argv[4]}.jpg')
