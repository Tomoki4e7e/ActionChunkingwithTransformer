"""image features at the 18 robot misses that were later regrasped -> out/img_robot.npz"""
import sys; from pathlib import Path; A=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(A/'progress_encoder'))
from extract import *; import pandas as pd; from PIL import Image
m=Planner(CKPT,'cuda').model; seg=pd.read_csv(A/'regrasp_from_logs/out/segments.csv'); at=pd.read_csv(A/'real_1224/regrasp/attempts.csv'); at=at[at.side=='R']; o={}
for r in seg.itertuples():
    g=at[(at.run==r.run)&(at.close<r.close)&(at.label=='empty')].sort_values('close')
    if len(g):
        c=int(g.close.iloc[-1]); o[r.run]=image(m,[np.array(Image.open(ROOT/'output/online'/r.run/f'inputs/{c+k:06d}.png').convert('RGB')) for k in (-3,5)])
np.savez(A/'progress_latent/out/img_robot.npz',**o); print(len(o))
