from models import *
M=pd.read_csv(TP/'out/meta.csv',keep_default_na=False); S,C=np.load(TP/'out/cache_S.npy'),np.load(TP/'out/cache_C.npy'); I=np.load(TP/'out/cache_I.npy',mmap_mode='r')
for n in CK: m=Mod2(n); np.savez(TP/f'out/pred_{n}.npz',p=m(S,I,C,M.i.to_numpy()).astype(np.float32)); print('済',n,flush=True); del m; torch.cuda.empty_cache()
