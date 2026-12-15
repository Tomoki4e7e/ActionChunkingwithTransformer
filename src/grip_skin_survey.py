"""Survey for the tactile encoder (docs/tactile_encoder.md): which recorded channel can stand in for the
gripper grip force, and how many demo frames have the tactile finger on skin (the mannequin foot) rather
than on the sock.

1) Grip-force channels. The 18 joints per step are [left arm 0-6, left finger 7-8, right arm 9-15, right
   finger 16-17] (link10..link27 of /torobo/torobo_states). The finger joints have no force sensor of their
   own, so the candidates are their link_effort (raw torque.csv), link_external_effort (raw
   external_torque.csv) and the Savitzky-Golay filtered external effort stored in robot_states.npy.
   Per gripper and candidate, over the dataset interval of every episode:
     open / closed   mean and sd before the close command and while closed (width below the
                     tactile_alignment.py threshold)
     separation      |closed mean - open mean| / open sd: does the channel see the grasp at all
     saturation      fraction of closed frames within 1 % of the channel's largest |value|: a clipped
                     effort cannot carry the grip strength
     rho_contact     Spearman correlation, closed frames only, with the tactile contact strength
                     |tactile - episode baseline| of the same gripper: pooled, and the median over episodes
                     (within-episode variation, free of per-episode offsets)
   A usable grip-force channel separates open from closed, is not saturated and follows the contact.

2) Skin contact. A frame of one gripper is
     touch        contact strength above noise_margin x the 95th percentile seen while that gripper is open
     near_foot / near_sock   pixels of the foot / sock mask within --radius px (square) of the gripper
                     mask on that gripper's half of the image (image left = robot left, head camera)
   and is labelled skin_candidate (touch, near_foot >= --min_px and more foot than sock), sock (touch,
   near_sock >= --min_px and more sock than foot), touch_unknown (touch, neither) or no_touch. The image is
   2-D: a finger in front of the foot also counts as near it, so the candidates are for manual checking
   (contact sheets), not labels. Runs of >= --min_run skin_candidate frames are listed as intervals, with
   foot_area_ratio = foot mask area / its episode median: far from 1 usually means a mask error (the foot
   label spilling onto the robot), not skin contact.

Outputs in --out: grip_channels.csv, frames.csv, skin_intervals.csv, summary.json, sheets/<split>_<n>.png.

Usage:
  python src/grip_skin_survey.py --out output/grip_skin_survey
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.stats import spearmanr

from tactile_alignment import GRIPPERS, first_below

FINGER = {'left': (7, 8), 'right': (16, 17)}     # finger joint columns of the 18-joint vectors
EXT_START = 18                                   # external torque columns in robot_states.npy
BASELINE_FRAMES = 5
LABELS = ('no_touch', 'touch_unknown', 'sock', 'skin_candidate')


def unpack(packed, width):
    """(T, H, W/8) packbits -> (T, H, W) bool."""
    return np.unpackbits(np.asarray(packed), axis=-1)[..., :width].astype(bool)


def contact_strength(touch):
    """|tactile - baseline| per frame, baseline = the first frames (gripper open, no contact)."""
    touch = touch.astype(np.float64)
    return np.linalg.norm(touch - touch[:BASELINE_FRAMES].mean(0), axis=1)


def near_gripper(gripper, side, radius):
    """Pixels within `radius` (square, Chebyshev) of the gripper mask on one half of the image, per frame."""
    w = gripper.shape[2]
    half = np.zeros(w, bool)
    half[:w // 2] = side == 'left'
    half[w // 2:] = side == 'right'
    # Separable max filter: much faster than a disk dilation; no growth across time.
    return ndimage.maximum_filter(gripper & half, size=(1, 2 * radius + 1, 2 * radius + 1))


def count_in(near, region):
    return (near & region).reshape(len(near), -1).sum(1)


def label_frames(touch, near_foot, near_sock, min_px):
    label = np.full(len(touch), 'no_touch', object)
    label[touch] = 'touch_unknown'
    sock = touch & (near_sock >= min_px) & (near_sock >= near_foot)
    skin = touch & (near_foot >= min_px) & (near_foot > near_sock)
    label[sock] = 'sock'
    label[skin] = 'skin_candidate'
    return label


def runs(flags, min_run):
    """[start, end) of the True runs with at least min_run frames."""
    edges = np.diff(np.concatenate([[0], flags.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    keep = ends - starts >= min_run
    return list(zip(starts[keep].tolist(), ends[keep].tolist()))


def spearman(x, y):
    if len(x) < 10 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(spearmanr(x, y).statistic)


def load_split(dataset_dir, raw_dir, split):
    states = np.load(dataset_dir / split / 'robot_states.npy', mmap_mode='r')
    ends = np.load(dataset_dir / split / 'episode_end.npy')
    lengths = np.diff(np.concatenate([[0], ends]))
    table = pd.read_csv(dataset_dir / split / 'episodes.csv')
    for i, row in table.iterrows():
        n = int(lengths[i])
        x = np.asarray(states[i, :n], np.float64)
        session = raw_dir / split / row.episode
        effort = pd.read_csv(session / 'torque.csv', header=None).to_numpy()[row.start:row.end]
        external = pd.read_csv(session / 'external_torque.csv', header=None).to_numpy()[row.start:row.end]
        angle = pd.read_csv(session / 'angle.csv', header=None).to_numpy()[row.start:row.end]
        if len(effort) != n or not np.allclose(angle, x[:, :18]):
            raise ValueError(f'{session}: raw [{row.start}, {row.end}) does not match robot_states.npy episode {i}')
        yield i, row.episode, x, {'effort': effort, 'external': external, 'external_savgol': x[:, EXT_START:36]}


def grip_channel_table(records):
    rows = []
    for grip in GRIPPERS:
        for source in ('effort', 'external', 'external_savgol'):
            for joint in FINGER[grip]:
                vals = [r['channels'][source][:, joint] for r in records]
                big = max(np.abs(v).max() for v in vals) or 1.0
                op, cl, sat, cx, cy, per_ep = [], [], [], [], [], []
                for r, v in zip(records, vals):
                    g = r['grippers'][grip]
                    close = g['close']
                    op.append(v[:close] if close >= 0 else v)
                    if close < 0:
                        continue
                    closed = g['closed']
                    cl.append(v[closed])
                    sat.append(np.abs(v[closed]) >= 0.99 * big)
                    cx.append(v[closed])
                    cy.append(g['contact'][closed])
                    per_ep.append(spearman(v[closed], g['contact'][closed]))
                op, cl = np.concatenate(op), np.concatenate(cl) if cl else np.array([])
                rows.append(dict(
                    gripper=grip, source=source, joint=joint,
                    open_mean=op.mean(), open_sd=op.std(),
                    closed_mean=cl.mean() if len(cl) else np.nan, closed_sd=cl.std() if len(cl) else np.nan,
                    separation=abs(cl.mean() - op.mean()) / max(op.std(), 1e-9) if len(cl) else np.nan,
                    saturation=float(np.concatenate(sat).mean()) if sat else np.nan,
                    rho_contact_pooled=spearman(np.concatenate(cx), np.concatenate(cy)) if cx else np.nan,
                    rho_contact_episode_median=float(np.nanmedian(per_ep)) if per_ep else np.nan,
                    episodes_closed=len(per_ep)))
    return pd.DataFrame(rows)


def tile(image, masks, side, title, size=200, pad=30):
    """Raw crop | overlay crop around one gripper: foot red, sock green, gripper blue, foot outline yellow."""
    h, w = image.shape[:2]
    lo, hi = (0, w // 2) if side == 'left' else (w // 2, w)
    ys, xs = np.nonzero(masks['gripper'][:, lo:hi])
    if len(ys):
        cy, cx = int(ys.mean()), int(xs.mean()) + lo
    else:
        cy, cx = h // 4, (lo + hi) // 2
    half = max(pad, int(np.ptp(ys) // 2 + pad) if len(ys) else pad, int(np.ptp(xs) // 2 + pad) if len(xs) else pad)
    box = (max(cx - half, 0), max(cy - half, 0), min(cx + half, w), min(cy + half, h))
    over = image.astype(np.float32)
    for k, colour in (('foot', (255, 0, 0)), ('sock', (0, 255, 0)), ('gripper', (0, 0, 255))):
        over[masks[k]] = 0.5 * over[masks[k]] + 0.5 * np.array(colour)
    edge = masks['foot'] & ~ndimage.binary_erosion(masks['foot'])
    over[edge] = (255, 255, 0)
    crops = [Image.fromarray(a.astype(np.uint8)).crop(box).resize((size, size), Image.NEAREST) for a in (image, over)]
    out = Image.new('RGB', (2 * size, size + 14))
    out.paste(crops[0], (0, 14))
    out.paste(crops[1], (size, 14))
    ImageDraw.Draw(out).text((2, 1), title, fill=(255, 255, 0))
    return out


def contact_sheet(dataset_dir, split, intervals, path, columns=3, max_tiles=24):
    """One tile per interval, at its middle frame (see tile())."""
    if not intervals:
        return
    images = np.load(dataset_dir / split / 'camera_right.npy', mmap_mode='r')
    packed = {k: np.load(dataset_dir / split / f'camera_right_{k}.packbits.npy', mmap_mode='r')
              for k in ('foot', 'sock', 'gripper')}
    tiles = []
    for it in intervals[:max_tiles]:
        t = (it['start'] + it['end']) // 2
        image = np.asarray(images[it['index'], t])
        masks = {k: unpack(v[it['index'], t], image.shape[1]) for k, v in packed.items()}
        tiles.append(tile(image, masks, it['gripper'],
                          f"{split} ep{it['index']} {it['gripper']} t{it['start']}-{it['end']} "
                          f"closed={it['closed_frac']:.2f} foot={it['foot_area_ratio']:.2f}"))
    w, h = tiles[0].size
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new('RGB', (w * columns, h * rows))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % columns) * w, (k // columns) * h))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset_dir', type=Path, default=Path('dataset/prepro_data/sock_regrasping_dataset_v4_rgb'))
    p.add_argument('--raw_dir', type=Path, default=Path('dataset/raw_data/sock_regrasping_dataset_v4'))
    p.add_argument('--splits', nargs='+', default=['train', 'test', 'eval'])
    p.add_argument('--noise_margin', type=float, default=3.0, help='touch = contact > margin x open-state p95')
    p.add_argument('--radius', type=int, default=6, help='gripper mask dilation in pixels (320x240 image)')
    p.add_argument('--min_px', type=int, default=20, help='region pixels near the gripper to count as near')
    p.add_argument('--min_run', type=int, default=3, help='frames for a skin_candidate interval (10 Hz)')
    p.add_argument('--out', type=Path, default=Path('output/grip_skin_survey'))
    args = p.parse_args()

    records = []
    for split in args.splits:
        masks = {k: np.load(args.dataset_dir / split / f'camera_right_{k}.packbits.npy', mmap_mode='r')
                 for k in ('foot', 'sock', 'gripper')}
        width = np.load(args.dataset_dir / split / 'camera_right.npy', mmap_mode='r').shape[3]
        for i, name, x, channels in load_split(args.dataset_dir, args.raw_dir, split):
            n = len(x)
            m = {k: unpack(v[i, :n], width) for k, v in masks.items()}
            foot_area = m['foot'].reshape(n, -1).sum(1)
            grippers = {}
            for grip, (sl, w_index, threshold) in GRIPPERS.items():
                near = near_gripper(m['gripper'], grip, args.radius)
                grippers[grip] = dict(
                    close=first_below(x[:, w_index], threshold), closed=x[:, w_index] < threshold,
                    contact=contact_strength(x[:, sl]),
                    near_foot=count_in(near, m['foot']), near_sock=count_in(near, m['sock']))
            records.append(dict(split=split, index=i, episode=name, channels=channels, grippers=grippers,
                                foot_area=foot_area / max(np.median(foot_area), 1)))
        print(f'{split}: {sum(r["split"] == split for r in records)} episodes')

    # Touch threshold per gripper from the open (pre-close) frames of every episode.
    noise = {}
    for grip in GRIPPERS:
        quiet = [r['grippers'][grip]['contact'][BASELINE_FRAMES:max(r['grippers'][grip]['close'] - 5, BASELINE_FRAMES)]
                 for r in records]
        noise[grip] = float(np.percentile(np.concatenate(quiet), 95))

    frames, intervals = [], []
    for r in records:
        for grip, g in r['grippers'].items():
            touch = g['contact'] > args.noise_margin * noise[grip]
            g['label'] = label_frames(touch, g['near_foot'], g['near_sock'], args.min_px)
            frames.append(pd.DataFrame(dict(
                split=r['split'], index=r['index'], episode=r['episode'], gripper=grip, t=np.arange(len(touch)),
                closed=g['closed'], contact=g['contact'], near_foot=g['near_foot'], near_sock=g['near_sock'],
                label=g['label'])))
            for start, end in runs(g['label'] == 'skin_candidate', args.min_run):
                intervals.append(dict(split=r['split'], index=r['index'], episode=r['episode'], gripper=grip,
                                      start=start, end=end, frames=end - start,
                                      closed_frac=float(g['closed'][start:end].mean()),
                                      contact_median=float(np.median(g['contact'][start:end])),
                                      near_foot_median=float(np.median(g['near_foot'][start:end])),
                                      foot_area_ratio=float(np.median(r['foot_area'][start:end]))))

    args.out.mkdir(parents=True, exist_ok=True)
    grip_table = grip_channel_table(records)
    grip_table.to_csv(args.out / 'grip_channels.csv', index=False, float_format='%.4g')
    frames = pd.concat(frames, ignore_index=True)
    frames.to_csv(args.out / 'frames.csv', index=False, float_format='%.4g')
    intervals = pd.DataFrame(intervals, columns=['split', 'index', 'episode', 'gripper', 'start', 'end', 'frames',
                                                 'closed_frac', 'contact_median', 'near_foot_median',
                                                 'foot_area_ratio'])
    intervals.to_csv(args.out / 'skin_intervals.csv', index=False, float_format='%.4g')
    for split, group in intervals.sort_values('frames', ascending=False).groupby('split'):
        items = group.to_dict('records')
        for k in range(0, len(items), 24):
            contact_sheet(args.dataset_dir, split, items[k:k + 24], args.out / 'sheets' / f'{split}_{k // 24}.png')

    counts = frames.groupby(['split', 'gripper'])['label'].value_counts().unstack(fill_value=0)
    counts = counts.reindex(columns=LABELS, fill_value=0)
    with_skin = intervals.groupby(['split', 'gripper'])['episode'].nunique()
    summary = dict(
        args={k: str(v) for k, v in vars(args).items()},
        touch_threshold={g: args.noise_margin * v for g, v in noise.items()},
        frame_labels={f'{s}/{g}': row.to_dict() for (s, g), row in counts.iterrows()},
        skin_intervals={f'{s}/{g}': dict(intervals=int(((intervals.split == s) & (intervals.gripper == g)).sum()),
                                         episodes=int(with_skin.get((s, g), 0)),
                                         frames=int(intervals[(intervals.split == s) & (intervals.gripper == g)].frames.sum()))
                        for s in args.splits for g in GRIPPERS},
        episodes={s: sum(r['split'] == s for r in records) for s in args.splits})
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    pd.set_option('display.width', 200)
    print('\n== grip-force candidates ==')
    print(grip_table.drop(columns=['episodes_closed']).to_string(index=False, float_format='%.3g'))
    print('\n== frame labels ==')
    print(counts.to_string())
    print('\n== skin_candidate intervals ==')
    print(pd.DataFrame(summary['skin_intervals']).T.to_string())
    print(f'\nwrote {args.out}')


if __name__ == '__main__':
    main()
