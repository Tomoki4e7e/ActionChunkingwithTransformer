import cv2,numpy as np; from pathlib import Path
R=Path(__file__).resolve().parents[2]/'output/online'; Z=2
def tile(r,t):
    f=R/r/'inputs'/f'{t:06d}.png'; im=cv2.imread(str(f)); im=im if im is not None else np.zeros((240,320,3),np.uint8); v=cv2.resize(cv2.convertScaleAbs(im[0:130,60:240],alpha=1.5,beta=15),None,fx=Z,fy=Z); cv2.putText(v,f'{r[-9:]} {t}',(4,252),0,.5,(0,255,255),1); return v
S={'02':('eval_m4hs_switch_12.5cm_02',[20,150,160,172,184,205,230,270,285,293,298,320,331,336,380,470]),'04':('eval_m4hs_switch_12.5cm_04',[20,160,172,185,200,250,350,450,540,557,570,650,740,800,888,940]),'01':('eval_m4hs_switch_12.5cm_01',[165,250,350,440,450,500,600,700,800,900,970,980,1050,1100,1150,1199]),'06':('eval_m4hs_switch_12.5cm_06',[161,180,200,214,230,260,300,350,400,450,500,550,600,625,640,680])}
for k,(r,ts) in S.items(): cv2.imwrite(str(Path(__file__).parent/f'out/sheet0_{k}.jpg'),np.vstack([np.hstack([tile(r,t) for t in ts[i:i+4]]) for i in range(0,16,4)]))
