"""Read-only: time spacing of the saved demo steps (camera frames and the joint samples saved with them) on every 5th of the 100 training demos,
inside the trimmed interval used for training (prepro episodes.csv start..end). Robot runs of 12-23 (inference.csv time) for comparison. -> out/demo_timing.txt"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; RAW = ROOT / 'dataset/raw_data/sock_regrasping_dataset_v4'
eps = pd.read_csv(ROOT / 'dataset/prepro_data/sock_regrasping_dataset_v4_rgb/train/episodes.csv')
cam, st, match, per = [], [], [], []
for _, r in eps.iloc[::5].iterrows():
    d = next(RAW.glob(f'*/{r.episode}')); ct = pd.read_csv(d / 'camera_time.csv').timestamp.to_numpy()
    ang = pd.read_csv(d / 'angle.csv', header=None).to_numpy()
    raw = pd.read_csv(d / 'raw/robot_state.csv', usecols=lambda c: c in ('timestamp', 'receive_time') or c.endswith('_position'))
    pos = raw[[c for c in raw if c.endswith('_position')]].to_numpy()[:, :ang.shape[1]]; rt = raw.receive_time.to_numpy()
    a, b = int(r.start), int(r.end)
    dc = np.diff(ct[a:b + 1]); cam.append(dc)
    # joint sample saved at each step: the raw message whose values equal the saved row, latest one received before the camera time + 0.2 s
    ts = []
    for t in range(a, b + 1):
        hit = np.flatnonzero(np.all(np.abs(pos - ang[t]) < 1e-5, 1))
        hit = hit[rt[hit] <= ct[t] + .2]
        ts.append(raw.timestamp.to_numpy()[hit[-1]] if len(hit) else np.nan)
    ts = np.array(ts); match.append(np.isfinite(ts).mean()); st.append(np.diff(ts))
    per.append(dict(ep=r.episode, cam_mean=dc.mean(), cam_med=np.median(dc), state_mean=np.nanmean(np.diff(ts)), state_med=np.nanmedian(np.diff(ts)), matched=np.isfinite(ts).mean()))
q = lambda x: f'mean {np.nanmean(x):.4f} median {np.nanmedian(x):.4f} sd {np.nanstd(x):.4f} p5 {np.nanpercentile(x, 5):.4f} p95 {np.nanpercentile(x, 95):.4f} min {np.nanmin(x):.4f} max {np.nanmax(x):.4f}'
C, S = np.concatenate(cam), np.concatenate(st)
robot = []
for f in sorted((ROOT / 'output/online').glob('eval_*/inference.csv')):
    if f.stat().st_mtime < pd.Timestamp('2026-12-23').timestamp(): continue
    d = pd.read_csv(f, nrows=2000); col = next((c for c in d.columns if c in ('image_monotonic_s', 'time', 'timestamp')), None)
    if col: robot.append(np.diff(d[col].to_numpy(float)))
txt = (f'training demos (every 5th of 100: {len(per)}), trimmed training interval\n camera step dt (s): {q(C)}\n saved joint sample dt (s): {q(S)}; '
       f'saved rows matched to a raw message: {np.mean(match):.3f}\n per demo:\n{pd.DataFrame(per).round(4).to_string(index=False)}\n')
if robot: R = np.concatenate(robot); txt += f'robot runs 12-23 ({len(robot)}), control step dt (s): {q(R)}\n'
print(txt); open(Path(__file__).parent / 'out/demo_timing.txt', 'w').write(txt)
