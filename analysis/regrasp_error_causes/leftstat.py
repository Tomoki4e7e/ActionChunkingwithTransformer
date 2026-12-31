"""左手の上昇と右手の相関を、1回目が空振りの試行で、開いた手の戻り等と併せて確認（後から）; 左手の静止時の追従誤差"""
import pandas as pd,numpy as np; from pathlib import Path
Q=pd.read_csv(Path(__file__).parent/'out/cycles2.csv'); f=Q[Q.n==1].set_index('run'); w=Q[(Q.n>1)&Q.prevmiss&Q.run.map(f.miss).astype(bool)]; 
g=pd.DataFrame(dict(dL=(w.left_mm-w.run.map(f.left_mm)).groupby(w.run).mean(),dR=(w.hx-w.run.map(f.hx)).groupby(w.run).mean(),dC=(w.cuff_mm-w.run.map(f.cuff_mm)).groupby(w.run).mean())); print(len(g),g.corr().round(2).to_string()); print('12.5cm',g[g.index.str.contains('12.5')].round(0).to_string())
