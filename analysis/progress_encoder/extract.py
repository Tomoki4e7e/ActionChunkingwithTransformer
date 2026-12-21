"""Compact per-frame features, every 2nd frame (0.2 s): image tokens of the frozen OFF16K backbone (mean + max over the grid, float16),
joints 18, torque 18 and tactile 180 relative to the first 5 frames (empty-close pattern removed). One episode at a time, no raw images kept.
  python extract.py pilot | all   -> feat/<src>__<episode>.npz"""
import resource, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'analysis/slip_diagnosis')]
from regrasp_reach_eval import Planner, demo_episodes, real_episodes
from replay import CKPT
STEP = 2

def contact(S):
    P = np.load(ROOT / 'log/tactile_empty_pattern/both.npz'); out = []
    for tac, k in ((slice(126, 216), 'left'), (slice(36, 126), 'right')):
        C = S[:, tac].astype(np.float64); C = C - C[:5].mean(0); out += [C - np.outer(C @ P[f'{k}_u'], P[f'{k}_u'])]
    return np.concatenate(out, 1)

@torch.inference_mode()
def image(model, frames):
    x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().div(255).cuda()[:, None]
    f = model.model.input_proj(model.model.backbones[0](model.image_input(x)[:, 0])[0][0]).flatten(2)
    return torch.cat([f.mean(2), f.amax(2)], 1).half().cpu().numpy()

def episodes():
    for sp in ('train', 'eval', 'test'): yield from demo_episodes(ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb', sp)
    yield from real_episodes(str(ROOT / 'output/online/eval_off16k*'))

if __name__ == '__main__':
    torch.set_num_threads(4); model = Planner(CKPT, 'cuda').model; (HERE / 'feat').mkdir(exist_ok=True); start, n = time.time(), 0
    for e in episodes():
        path = HERE / 'feat' / f"{e['src']}__{e['name']}.npz"
        if path.is_file(): continue
        S, ts = e['S'], np.arange(0, len(e['S']), STEP); C = contact(S)
        F = np.concatenate([image(model, [np.array(e['img'](int(t))) for t in ts[a:a + 64]]) for a in range(0, len(ts), 64)])
        np.savez(path, image=F, joint=S[ts][:, :18].astype(np.float32), torque=(S[ts][:, 18:36] - S[:5, 18:36].mean(0)).astype(np.float32), touch=(C[ts] / 1000).astype(np.float16), t=ts); n += 1
        if sys.argv[1] == 'pilot' and n == 3 or time.time() - start > 100: break
    print(n, 'episodes', round(time.time() - start), 's, peak', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2), 'GB')
