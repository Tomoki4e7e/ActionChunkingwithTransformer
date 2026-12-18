"""Where does an ACT checkpoint look?  Attention evaluation on recorded episodes.

For every evaluated frame the policy runs as at inference (z = 0) and forward hooks read
  * the cross-attention of decoder layer 1 -- the only decoder layer whose output reaches the
    action head in this ACT (hs[0]) -- from the first --queries action queries (the actions that
    are actually executed), averaged over heads, and
  * the encoder self-attention, for an attention rollout that maps memory tokens back to their
    image cells (the encoder mixes tokens, so raw decoder attention is only approximate).
Memory = [z, state, (tactile)] + 8 x 10 image tokens (ResNet-18 stride 32 on 240 x 320).

Per frame it records
  vision_share     attention on image tokens / all memory tokens; vision_lift divides it by the
                   token-count share (80/83), so 1 means no preference for vision over state
  z/state/tactile_attn  attention on each non-image token (uniform would be 1/83 = 0.012)
  <region>_mass    share of the image attention inside a region, from the packed masks:
                   garment (sock), body (foot), robot, gripper, background, and
                   interaction = dilated garment-body boundary (the opening) + dilated grippers
  <region>_lift    mass / region area share  (1 = no preference, >1 = attends to it)
  cx, cy, entropy  attention centroid (pixels of the 320 x 240 input) and spread
  phase            reach (grippers open, before the first grasp), grasp (+-3 frames of a
                   gripper closing below 25 mm), manipulate (closed), release (open afterwards)
and writes per_frame.csv, summary.csv (checkpoint x phase means, centroid spread = stability)
and overlay sheets.

  python src/attention_eval.py --ckpt log/.../policy_last.ckpt [more.ckpt ...] \
      --dataset_dir dataset/prepro_data/sock_regrasping_dataset_v4_rgb --split test --stride 5
"""
import argparse
import csv
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from policy import ACTPolicy

GRIPPER_DIMS = (7, 16)          # Opening in metres in the 216-d state (0 .. 0.05).
CLOSED_BELOW = 0.025            # Same 25 mm criterion as dataset_Inoue.yaml.
GRASP_WINDOW = 3
GRID = (8, 10)
REGION_FILES = {'garment': 'sock', 'body': 'foot', 'robot': 'robot', 'gripper': 'gripper'}


def phases(states):
    """Phase label per frame from both gripper openings."""
    closed = (states[:, list(GRIPPER_DIMS)] < CLOSED_BELOW).any(axis=1)
    labels = np.where(closed, 'manipulate', 'reach').astype(object)
    onsets = np.flatnonzero(closed[1:] & ~closed[:-1]) + 1
    if len(onsets):
        labels[onsets[0]:][~closed[onsets[0]:]] = 'release'
    for t in onsets:
        labels[max(0, t - GRASP_WINDOW):t + GRASP_WINDOW + 1] = 'grasp'
    return labels


def load_policy(ckpt, device, state_transform=False):
    """state_transform: the caller applies the checkpoint's state transform (tactile_empty_pattern.py) to the states."""
    config = yaml.safe_load(ckpt.with_name('config.yaml').read_text())
    if config.get('tactile_empty_pattern') and not state_transform:
        raise ValueError(f'{ckpt}: trained with --tactile_empty_pattern, which this evaluator does not apply to the '
                         'states; use src/regrasp_reach_eval.py Planner')
    model = ACTPolicy(dict(config, device=device, pretrained_backbone=False), model_argv=[])
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    model.to(device).eval()
    with np.load(ckpt.with_name('dataset_stats.npz')) as stats:
        norm = {k: torch.as_tensor(stats[k], dtype=torch.float32, device=device) for k in ('qpos_mean', 'qpos_std')}
    return model, config, norm


class AttentionTap:
    """Collect decoder-layer-1 cross-attention and all encoder self-attentions."""

    def __init__(self, model):
        transformer = model.model.transformer
        self.weights = {}
        self.handles = [transformer.decoder.layers[0].multihead_attn.register_forward_hook(self.save('decoder'))]
        for i, layer in enumerate(transformer.encoder.layers):
            self.handles.append(layer.self_attn.register_forward_hook(self.save(f'encoder{i}')))

    def save(self, name):
        def hook(module, inputs, output):
            self.weights[name] = output[1].detach()  # (batch, queries, keys), heads averaged
        return hook

    def rollout(self, queries):
        """Decoder attention of the executed queries mapped through the encoder layers."""
        decoder = self.weights['decoder'][:, :queries].mean(1)  # (batch, memory)
        flow = None
        for i in range(len(self.handles) - 1):
            attn = self.weights[f'encoder{i}']
            attn = 0.5 * attn + 0.5 * torch.eye(attn.shape[-1], device=attn.device)
            attn = attn / attn.sum(-1, keepdim=True)
            flow = attn if flow is None else attn @ flow
        rolled = decoder if flow is None else torch.einsum('bm,bmn->bn', decoder, flow)
        return decoder, rolled

    def close(self):
        for handle in self.handles:
            handle.remove()


def unpack(packed, width=320):
    return np.unpackbits(packed, axis=-1, count=width).astype(bool)


def coverage(mask):
    """Fraction of each 8 x 10 token cell covered by a 240 x 320 mask."""
    return cv2.resize(mask.astype(np.float32), GRID[::-1], interpolation=cv2.INTER_AREA)


def frame_regions(region_arrays, ep, t):
    masks = {name: unpack(arr[ep, t]) for name, arr in region_arrays.items()}
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    garment, body = masks['garment'].astype(np.uint8), masks['body'].astype(np.uint8)
    boundary = (cv2.dilate(garment, kernel) & cv2.dilate(body, kernel)).astype(bool)
    interaction = boundary
    if 'gripper' in masks:
        interaction = interaction | cv2.dilate(masks['gripper'].astype(np.uint8), kernel).astype(bool)
    masks['interaction'] = interaction
    known = masks['garment'] | masks['body'] | masks.get('robot', np.zeros_like(boundary))
    if 'robot' in masks:
        masks['background'] = ~known
    return masks


def heat_overlay(rgb, heat, label):
    heat = cv2.resize(heat / max(heat.max(), 1e-8), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
    color = cv2.applyColorMap(np.uint8(255 * heat.clip(0, 1)), cv2.COLORMAP_JET)
    out = cv2.addWeighted(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0.55, color, 0.45, 0)
    cv2.putText(out, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ckpt', type=Path, nargs='+', required=True)
    parser.add_argument('--dataset_dir', type=Path, required=True)
    parser.add_argument('--split', default='test')
    parser.add_argument('--episodes', type=int, nargs='*', help='Episode indices (default: all)')
    parser.add_argument('--stride', type=int, default=5, help='Evaluate every n-th frame')
    parser.add_argument('--queries', type=int, default=5, help='Executed actions per chunk (adoption length)')
    parser.add_argument('--sheet_episodes', type=int, default=3, help='Episodes drawn as overlay sheets')
    parser.add_argument('--out', type=Path, default=Path('output/attention_eval'))
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--heat', choices=['rollout', 'decoder'], default='rollout',
                        help='Region metrics from the attention rollout (default) or from the raw decoder-layer-1 '
                             'cross-attention, which is what --attn_guide_weight (D-2) optimizes')
    args = parser.parse_args()

    split = args.dataset_dir / args.split
    images = np.load(split / 'camera_right.npy', mmap_mode='r')
    states = np.load(split / 'robot_states.npy', mmap_mode='r')
    ends = np.load(split / 'episode_end.npy')
    lengths = np.diff(ends, prepend=0)
    regions = {}
    for name, suffix in REGION_FILES.items():
        path = split / f'camera_right_{suffix}.packbits.npy'
        if path.is_file():
            regions[name] = np.load(path, mmap_mode='r')
    if not {'garment', 'body'} <= set(regions):
        raise SystemExit(f'{split} needs camera_right_sock/foot.packbits.npy')
    names = None
    if (split / 'episodes.csv').is_file():
        names = [r['episode'] for r in csv.DictReader((split / 'episodes.csv').open())]
    episodes = args.episodes if args.episodes is not None else list(range(len(lengths)))
    region_names = [*regions, 'interaction'] + (['background'] if 'robot' in regions else [])
    print(f'{len(episodes)} episodes, regions: {region_names}', flush=True)
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for ckpt in args.ckpt:
        tag = f'{ckpt.parent.parent.name}/{ckpt.parent.name}/{ckpt.stem}'
        model, config, norm = load_policy(ckpt, args.device)
        if config.get('image_mode', 'rgb') != 'rgb':
            raise SystemExit(f'{ckpt}: attention_eval expects an RGB checkpoint')
        prefix = 3 if config.get('separate_tactile_token') else 2
        tap = AttentionTap(model)
        for k, ep in enumerate(episodes):
            frames = np.arange(0, lengths[ep], args.stride)
            labels = phases(np.asarray(states[ep, :lengths[ep]]))
            sheet_frames = set(np.linspace(0, len(frames) - 1, 8).astype(int)) if k < args.sheet_episodes else set()
            tiles = []
            for b in range(0, len(frames), args.batch):
                ts = frames[b:b + args.batch]
                rgb = np.asarray(images[ep, ts])
                image = torch.from_numpy(rgb).to(args.device).permute(0, 3, 1, 2).float().div(255)[:, None]
                qpos = (torch.as_tensor(np.asarray(states[ep, ts]), dtype=torch.float32, device=args.device)
                        - norm['qpos_mean']) / norm['qpos_std']
                with torch.inference_mode():
                    model(qpos, image)
                decoder, rolled = tap.rollout(args.queries)
                if decoder.shape[-1] != prefix + GRID[0] * GRID[1]:
                    raise SystemExit(f'Unexpected memory length {decoder.shape[-1]} (prefix {prefix} + {GRID} image tokens)')
                for i, t in enumerate(ts):
                    raw = decoder[i].cpu().numpy()
                    source = raw if args.heat == 'decoder' else rolled[i].cpu().numpy()
                    heat = source[prefix:].reshape(GRID)
                    vision_share = float(raw[prefix:].sum() / raw.sum())
                    heat = heat / heat.sum()
                    masks = frame_regions(regions, ep, t)
                    row = {'checkpoint': tag, 'episode': names[ep] if names else ep, 'frame': int(t),
                           'phase': labels[t], 'vision_share': round(vision_share, 4),
                           # 1 = images get exactly their token-count share (80 of 82/83 tokens).
                           'vision_lift': round(vision_share / (GRID[0] * GRID[1] / len(raw)), 3)}
                    for j, token in enumerate(('z', 'state', 'tactile')[:prefix]):
                        row[f'{token}_attn'] = round(float(raw[j] / raw.sum()), 4)
                    for name in region_names:
                        cov = coverage(masks[name])
                        area = cov.mean()
                        mass = float((heat * cov).sum())
                        row[f'{name}_mass'] = round(mass, 4)
                        row[f'{name}_lift'] = round(mass / area, 3) if area > 1e-3 else ''
                    ys, xs = np.mgrid[0:GRID[0], 0:GRID[1]]
                    row['cx'] = round(float(((xs + 0.5) * 32 * heat).sum()), 1)
                    row['cy'] = round(float(((ys + 0.5) * 30 * heat).sum()), 1)
                    row['entropy'] = round(float(-(heat * np.log(heat + 1e-12)).sum() / np.log(heat.size)), 3)
                    rows.append(row)
                    if b + i in sheet_frames:
                        tiles.append(heat_overlay(rgb[i], heat, f'{t} {labels[t]} v={vision_share:.2f}'))
            if tiles:
                sheet = np.concatenate([np.concatenate(tiles[:4], 1), np.concatenate(tiles[4:8], 1)], 0)
                path = args.out / 'sheets' / tag.replace('/', '__') / f'{names[ep] if names else ep}.jpg'
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
            print(f'{tag} [{k + 1}/{len(episodes)}]', flush=True)
        tap.close()
        del model
        torch.cuda.empty_cache()

    keys = list(rows[0])
    with (args.out / 'per_frame.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    metrics = ['vision_share', 'vision_lift', 'z_attn', 'state_attn', *(['tactile_attn'] if 'tactile_attn' in rows[0] else []), *[f'{n}_mass' for n in region_names], *[f'{n}_lift' for n in region_names], 'entropy']
    summary = []
    for tag in dict.fromkeys(r['checkpoint'] for r in rows):
        for phase in ('all', 'reach', 'grasp', 'manipulate', 'release'):
            part = [r for r in rows if r['checkpoint'] == tag and (phase == 'all' or r['phase'] == phase)]
            if not part:
                continue
            entry = {'checkpoint': tag, 'phase': phase, 'frames': len(part)}
            for m in metrics:
                values = [float(r[m]) for r in part if r[m] != '']
                entry[m] = round(float(np.mean(values)), 4) if values else ''
            # Stability: spread of the attention centroid within the phase (pixels; lower = steadier).
            entry['centroid_spread_px'] = round(float(np.hypot(np.std([r['cx'] for r in part]),
                                                               np.std([r['cy'] for r in part]))), 1)
            summary.append(entry)
    with (args.out / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for entry in summary:
        print({k: entry[k] for k in ('checkpoint', 'phase', 'frames', 'vision_lift', 'state_attn', 'interaction_lift',
                                     'garment_lift', 'centroid_spread_px')})
    print(f'Wrote {args.out}/per_frame.csv, summary.csv, sheets/')


if __name__ == '__main__':
    sys.exit(main())
