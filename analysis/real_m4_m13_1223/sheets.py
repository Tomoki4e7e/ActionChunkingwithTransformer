"""Contact sheet per run: start, around each close/open, evenly spaced, last frames -> out/sheets/<run>.jpg. Bar: L/R C=closed O=open."""
from common import *
import cv2
(OUT/'sheets').mkdir(exist_ok=True);C=pd.read_csv(OUT/'closes.csv')
for p in runs():
    c=C[C.run==p.name[5:]];T=int(c['T'].iloc[0]);W=pd.read_csv(p/'inference.csv',usecols=['observed_7','observed_16']).to_numpy()
    want={0:'start',T-1:'last',T-15:''}
    for r in c.sort_values('n').itertuples():
        if r.n<=2: want[max(r.close-4,0)]=f'{r.side}{r.n}-4'
        want[min(r.close+7,T-1)]=f'{r.side}{r.n}+7'
        if r.open>0 and r.held>25: want[r.open-4]=f'{r.side}{r.n} open-4'; want[min(r.open+12,T-1)]=f'{r.side}{r.n} open+12'
        if r.held>60: want[r.close+r.held//2]=f'{r.side}{r.n} mid'
    ks=sorted(want);keep=[]
    for k in ks:
        if keep and k-keep[-1]<4 and k!=T-1: continue
        keep.append(k)
    n=20 if len(keep)<=20 else 30
    if len(keep)>n: keep=[keep[int(i)] for i in np.linspace(0,len(keep)-1,n).round()]
    while len(keep)<n:   # fill the largest gap
        g=np.diff(keep);i=int(g.argmax())
        if g[i]<8: break
        keep.insert(i+1,(keep[i]+keep[i+1])//2)
    tiles=[]
    for k in keep:
        im=cv2.imread(str(p/'inputs'/f'{k:06d}.png'));cv2.rectangle(im,(0,0),(319,15),(0,0,0),-1)
        s=lambda w:'C' if w<.025 else 'O'
        cv2.putText(im,f't{k} L{s(W[k,0])} R{s(W[k,1])} {want.get(k,"")}',(3,12),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1);tiles.append(im)
    while len(tiles)%5: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(OUT/'sheets'/f'{p.name[5:]}.jpg'),np.vstack([np.hstack(tiles[i:i+5]) for i in range(0,len(tiles),5)]),[1,88])
