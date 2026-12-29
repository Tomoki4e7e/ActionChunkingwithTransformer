"""keep only the 18 joint outputs of the plans: ../plan_touch_gap/cache/*.npz -> c18/*.npz (T,50,18 by age), so the plans need not be rebuilt"""
from pathlib import Path; import numpy as np
ME=Path(__file__).resolve().parent; (ME/'c18').mkdir(exist_ok=True); A=np.arange(50)
for f in sorted((ME.parent/'plan_touch_gap/cache').glob('*.npz')):
    if f.name.startswith('demo_n') or (ME/'c18'/f.name).is_file(): continue
    d=np.load(f); P=d['P'][...,:18]; T=len(P); q=np.arange(T)[:,None]-A; cut=d['cut']; ok=(q>=0)&(cut[np.maximum(q,0)]==cut[:,None]); np.savez_compressed(ME/'c18'/f.name,C=P[np.maximum(q,0),A],ok=ok,S=d['S'][:,:18])
