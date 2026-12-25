import cv2,numpy as np; from pathlib import Path
R=Path(__file__).resolve().parents[3]; O=R/'output/online'
def row(rs,t): return np.hstack([cv2.resize(cv2.imread(str(O/f'eval_m4r2bin_{r}/inputs/{t:06d}.png')),None,fx=1,fy=1)[0:170,40:270] for r in rs])
A=[f'm4r2_trial_12.5cm_{i:02d}' for i in range(1,11)]; B=[f'oldavg_12.5cm_{i:02d}' for i in range(1,5)]+[f'newavg_12.5cm_{i:02d}' for i in range(1,5)]; C=[f'm4r2_trial_15cm_{i:02d}' for i in range(1,9)]
rows=[row(A[:8],5),row(B,5),row(C,5)]
cv2.imwrite(str(Path(__file__).parent/'start.jpg'),np.vstack(rows)); print(cv2.imread(str(O/f'eval_m4r2bin_{A[0]}/inputs/000005.png')).shape)
