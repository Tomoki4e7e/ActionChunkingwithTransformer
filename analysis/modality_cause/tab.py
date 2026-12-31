from pathlib import Path
import numpy as np,pandas as pd
MG=Path(__file__).resolve().parent; A_=MG.parent; rng=np.random.default_rng(0); out=[]; say=lambda s:(print(s),out.append(s))
F=pd.read_csv(A_/'first_grasp_error/out/first2.csv').dropna(subset=['oxr']); F['cuff']=-2.58*F.oyr; DD=pd.read_csv(A_/'first_grasp_error/out/demo.csv'); DD=DD[DD.ok].dropna(subset=['oxr','oyr','left']); DD['cuff']=-2.58*DD.oyr
