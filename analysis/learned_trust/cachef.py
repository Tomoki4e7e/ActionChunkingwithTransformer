from data import *; from multiprocessing.pool import ThreadPool
r=sorted({f.stem.split('__')[1] for f in (ME/'z').glob('real__*')}|{f.stem.split('__')[1] for f in (ME/'z').glob('old__*')}); (ME/'rs').mkdir(exist_ok=True)
for x in r: np.save(ME/f'rs/{x}.npy',real_state(x).astype(np.float32))
print(len(r))
