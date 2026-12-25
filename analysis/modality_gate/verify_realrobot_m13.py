"""Offline check of the ⑬ support in the real-robot controller (src/rt_control_ACT_xela.py, ChunkPolicy). No ROS, no robot.
1. ⑬ through ChunkPolicy._normalized_chunk (the controller's own input path: resize, empty-pattern removal, normalisation) vs the
   offline evaluation loader (analysis/modality_gate/eval_act.py) on recorded robot frames: max difference of the 18 commands.
2. ⑬ in the controller: other touch -> arm commands identical, gripper commands change.
3. ④ and OFF16K: the edited controller vs the backup of the original (analysis/modality_gate/backup/): identical chunks.
   Also ⑬ through the ORIGINAL controller (what would happen without the edit: the split silently missing).
4. Time per forward on this GPU (while ⑫b trains on it).  -> out/verify_realrobot_m13.txt"""
import importlib.util, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / 'src'), str(ROOT / 'analysis/progress_act')]
torch.set_num_threads(3)
import rt_control_ACT_xela as NEW
from importlib.machinery import SourceFileLoader
spec = importlib.util.spec_from_loader('rt_old', SourceFileLoader('rt_old', str(HERE / 'backup/rt_control_ACT_xela.py.orig_20261223'))); OLD = importlib.util.module_from_spec(spec); spec.loader.exec_module(OLD)
from regrasp_reach_eval import real_episodes
C13 = ROOT / 'log/sock_v4/off_nogeom_noattn_handsplit/20261223_0721_38/policy_epoch_16000_seed_0.ckpt'
C4 = ROOT / 'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt'
OFF16K = ROOT / 'log/sock_v4/rgb_full_aug_d2_geom_w10_backbone_p03_camgeom_tacaug_sceneshift_empty_both_offset/20261218_2350_54/policy_epoch_16000_seed_0.ckpt'
mk = lambda mod, ck: mod.ChunkPolicy(ck, 'cuda', 1, True, 0.01, 1)
frames = []
for run in ('off16kr2bin_missL_15cm_03', 'off16kbin_missL_10cm_01', 'off16kbin_normal_10cm_01'):
    e = next(real_episodes(str(ROOT / 'output/online' / f'eval_{run}')), None)
    if e is None: continue
    for t in range(0, min(len(e['S']), 400), 40): frames.append((e['S'][t].astype(np.float64), e['img'](t)))
out = [f'{len(frames)} recorded robot frames (3 runs, every 40 steps)']
ARM, GRIP = [*range(7), *range(9, 16)], [7, 8, 16, 17]
chunks = lambda pol: np.stack([pol._normalized_chunk(img, s) for s, img in frames])
with torch.inference_mode():
    p13 = mk(NEW, C13); out.append(f'⑬ in the edited controller: modality_split = {p13.modality_split!r}')
    a13 = chunks(p13); den = a13[..., :18] * p13.astd[:18] + p13.amean[:18]
    import eval_act; from eval_act import G
    ev = G.E.Policy(C13); off = ev(np.stack([s for s, _ in frames]).astype(np.float32), [img for _, img in frames])
    out.append(f'1. controller vs offline evaluation (⑬, 18 commands): max |diff| {np.abs(den - off).max():.2e} (rad / m)')
    # 2. touch swap through the controller
    S2 = [(np.concatenate([s[:36], frames[(i + 5) % len(frames)][0][36:]]), img) for i, (s, img) in enumerate(frames)]
    b13 = np.stack([p13._normalized_chunk(img, s) for s, img in S2])
    out.append(f'2. other touch: arm commands max |diff| {np.abs(b13[..., ARM] - a13[..., ARM]).max():.2e}, gripper commands max |diff| {np.abs(b13[..., GRIP] - a13[..., GRIP]).max():.3f} (normalized)')
    o13 = mk(OLD, C13); c_old = chunks(o13)
    out.append(f'   ⑬ through the ORIGINAL controller (no split): arm commands differ by up to {np.abs(c_old[..., ARM] - a13[..., ARM]).max():.3f} (normalized) -> the edit is needed')
    del o13, p13, ev; torch.cuda.empty_cache()
    for name, ck in (('④', C4), ('OFF16K', OFF16K)):
        pn, po = mk(NEW, ck), mk(OLD, ck); dn, do = chunks(pn), chunks(po)
        out.append(f'3. {name}: edited vs original controller max |diff| {np.abs(dn - do).max():.2e}; modality_split = {pn.modality_split!r}')
        del pn, po; torch.cuda.empty_cache()
    # 4. timing
    for name, ck in (('⑬', C13), ('④', C4)):
        pol = mk(NEW, ck); s, img = frames[0]
        for _ in range(3): pol._normalized_chunk(img, s)
        ts = []
        for _ in range(50):
            torch.cuda.synchronize(); t0 = time.perf_counter(); pol._normalized_chunk(img, s); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
        out.append(f'4. {name} forward per step: median {1000 * np.median(ts):.1f} ms, 95 % {1000 * np.quantile(ts, .95):.1f} ms (budget 100 ms at 10 Hz)')
        del pol; torch.cuda.empty_cache()
txt = '\n'.join(out); print(txt); (HERE / 'out/verify_realrobot_m13.txt').write_text(txt + '\n')
