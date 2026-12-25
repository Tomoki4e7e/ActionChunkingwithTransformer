"""Stage 1 inputs (README.md): frozen ④ image features of every frame + the recorded states -> cache/.
  python features.py [--pilot]     demos (train / test / eval) and the robot scenes of miss_regrasp_eval/rollout.py
  python features.py clean         remove cache/
cache/<split>.npz: S (N, 216) float32, img (N, 2048) float16 (pool 1024 + spatial softmax T=1 1024), ep (N,) episode index,
t (N,) frame, names (episodes). cache/robot.npz: the same for frames c-3 .. c+15 of every robot scene (touch of the hand as in the
open-loop variant of rollout.py: miss = empty-close pattern while the recorded width < 10 mm, ctrl / real = recorded), plus scene
columns (run, side, close, mode, k = t - close) and base (touch zeroing baseline, mean of the run's first 5 frames)."""
import csv, shutil, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; CACHE = HERE / 'cache'
sys.path[:0] = [str(ROOT / 'analysis/reaim_diagnosis'), str(ROOT / 'analysis/progress_act'), str(ROOT / 'src')]
CKPT = ROOT / 'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt'
DATA = ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'
PILOT = '--pilot' in sys.argv


def image_features(p, imgs):
    """(B, 240, 320, 3) uint8 -> (B, 2048) float16: mean+max pool and spatial-softmax x, y of ④'s projected feature map."""
    import torch
    out = []
    for a in range(0, len(imgs), 64):
        with torch.inference_mode():
            x = torch.from_numpy(np.stack(imgs[a:a + 64])).permute(0, 3, 1, 2).float().div(255).cuda()[:, None]
            maps, _ = p.backbone(p.model.image_input(x)[:, 0]); f = p.model.model.input_proj(maps[0]); flat = f.flatten(2)
            Hh, Ww = f.shape[2:]
            ys, xs = torch.meshgrid(torch.linspace(-1, 1, Hh, device=f.device), torch.linspace(-1, 1, Ww, device=f.device), indexing='ij')
            w = torch.softmax(flat, 2)
            out.append(torch.cat([flat.mean(2), flat.amax(2), (w * xs.flatten()).sum(2), (w * ys.flatten()).sum(2)], 1).half().cpu().numpy())
    return np.concatenate(out)


def demos(p):
    for sp in ('train', 'test', 'eval'):
        st = np.load(DATA / sp / 'robot_states.npy', mmap_mode='r'); im = np.load(DATA / sp / 'camera_right.npy', mmap_mode='r')
        L = np.diff(np.load(DATA / sp / 'episode_end.npy'), prepend=0); names = [e['episode'] for e in csv.DictReader((DATA / sp / 'episodes.csv').open())]
        n = {'train': 6, 'test': 4, 'eval': 2}[sp] if PILOT else len(names)
        S, F, E, T = [], [], [], []
        for i in range(n):
            S.append(np.asarray(st[i, :L[i]], np.float32)); F.append(np.concatenate([image_features(p, np.asarray(im[i, a:min(a + 128, L[i])])) for a in range(0, L[i], 128)]))
            E.append(np.full(L[i], i)); T.append(np.arange(L[i]))
            print(sp, i, L[i], flush=True)
        np.savez(CACHE / f'{sp}.npz', S=np.concatenate(S), img=np.concatenate(F), ep=np.concatenate(E), t=np.concatenate(T), names=np.array(names[:n]))


def robot(p):
    sys.path.insert(0, str(ROOT / 'analysis/miss_regrasp_eval'))
    import rollout as R
    from regrasp_reach_eval import real_episodes
    todo = R.scenes()
    if PILOT: todo = todo[:6]
    cols = {k: [] for k in ('S', 'img', 'run', 'side', 'close', 'mode', 'k', 'base')}; cache = {}
    for run, side, c, mode in todo:
        if run not in cache: cache = {run: next(real_episodes(str(ROOT / 'output/online' / f'eval_{run}')))}
        e = cache[run]; S = e['S'].astype(np.float32); ts = np.arange(c - 3, c + 16); x = S[ts].copy()
        if mode == 'miss':
            base = S[:5, R.TAC[side]].mean(0); closed = S[ts, R.WIDTH[side]] < .010
            x[:, R.TAC[side]] = np.where(closed[:, None], base + R.EMPTY_NORM[side] * R.PATTERN[f'{R.KEY[side]}_u'], base)
        cols['S'].append(x); cols['img'].append(image_features(p, [e['img'](int(t)) for t in ts]))
        for k, v in (('run', run), ('side', side), ('close', c), ('mode', mode)): cols[k].append(np.full(len(ts), v))
        cols['k'].append(ts - c); cols['base'].append(np.repeat(S[:5, 36:216].mean(0)[None], len(ts), 0)); print(run, side, mode, flush=True)
    np.savez(CACHE / 'robot.npz', **{k: np.concatenate(v) for k, v in cols.items()})


if __name__ == '__main__':
    if sys.argv[1:2] == ['clean']:
        shutil.rmtree(CACHE, ignore_errors=True); sys.exit()
    import torch; torch.set_num_threads(3)
    import diagnose as D
    CACHE.mkdir(exist_ok=True); p = D.policy(str(CKPT))
    demos(p); robot(p)
    print('done', sorted(f.name for f in CACHE.glob('*.npz')))
