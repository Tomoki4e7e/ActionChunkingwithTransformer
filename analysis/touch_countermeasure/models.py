"""各モデルに同じ入力を与える -> out/pred_<名前>.npz（両腕と幅の計画）。使い方: models.py 名前=チェックポイント ..."""
import sys,os; sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
from pathlib import Path
TC=Path(__file__).resolve().parent; R=TC.parents[1]; sys.path[:0]=[str(R/'src'),str(R/'analysis/modality_gate')]; os.chdir(R)
import numpy as np,torch; torch.set_num_threads(2)
import eval_act; import regrasp_reach_eval as RE; RE.load_policy=eval_act.load_policy
S=np.load(TC/'out/cache_S.npy'); I=np.load(TC/'out/cache_I.npy',mmap_mode='r'); import pandas as pd; ix=pd.read_csv(TC/'out/meta.csv').i.to_numpy()
def predict(P,S,bs=128): return np.concatenate([P(list(S[a:a+bs]),[I[j] for j in ix[a:a+bs]])[...,:18] for a in range(0,len(S),bs)]).astype(np.float32)
if __name__=='__main__':
    for a in sys.argv[1:]:
        n,c=a.split('='); P=RE.Planner(R/'log/sock_v4'/c,'cuda:0')
        if P.residual is not None: print('飛ばす（履歴の特徴が要る）',n); continue
        np.savez(TC/f'out/pred_{n}.npz',p=predict(P,S)); print('済',n,flush=True); del P; torch.cuda.empty_cache()
