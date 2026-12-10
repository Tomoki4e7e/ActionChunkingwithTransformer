"""What does an ACT checkpoint depend on?  Perturbation sensitivity on recorded episodes.

Attention weights say where the decoder reads, not what the actions depend on (the encoder mixes
tokens). This tool changes part of the input image and measures how much the predicted action
chunk moves (policy at inference: z = 0, no temporal aggregation):

  protected   the D-2 / C-2 protected region (dilated gripper + garment-body contact zone) is
              filled (heavy blur by default, --fill mean for a flat mean color, --fill swap for the
              same place in another episode: real content that no augmentation produces)
  control     the same mask shape shifted to where it overlaps the protected region < 10 %,
              filled the same way (mean of --controls placements)
  garment / body / gripper   that whole region filled
  background  everything that is not garment/body/robot recolored with a random flat color,
              shading kept (as in stage B)
  color       global brightness x0.7 and hue +0.05 (lighting change)
  whole       the entire image filled: how much the actions depend on vision at all

Per frame and perturbation:
  <p>_delta_deg   mean |action(perturbed) - action(original)| over the first --horizon actions
                  and the 14 arm joints, in degrees
  <p>_err_deg     the same against the recorded future joints (base_err_deg = unperturbed error)
and summary.csv adds, per checkpoint x phase:
  selectivity     protected_delta / control_delta: > 1 means the actions depend more on the
                  protected region than on an equally large region elsewhere
Perturbations use a fixed seed per frame, so every checkpoint sees identical inputs.

  python src/sensitivity_eval.py --ckpt log/.../policy_last.ckpt [more.ckpt ...] \\
      --dataset_dir dataset/prepro_data/sock_regrasping_dataset_v4_rgb --split test --stride 5
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import functional as TF

from attention_eval import REGION_FILES, load_policy, phases, unpack
from mask_augment import MaskAugmentConfig, protected_region, random_color, recolor

ARMS = [*range(7), *range(9, 16)]  # Left J1-J7, right J1-J7 (radians).
PERTURBATIONS = ('protected', 'control', 'garment', 'body', 'gripper', 'background', 'color', 'whole')


def blurred(image):
    """Heavy blur (about sigma 8 px): keeps the colors, removes shape and detail."""
    small = F.interpolate(image[None], scale_factor=1 / 16, mode='area')
    return F.interpolate(small, size=image.shape[1:], mode='bilinear', align_corners=False)[0]


def fill(image, mask, how, other=None):
    if not mask.any():
        return image
    alpha = F.avg_pool2d(mask.float()[None, None], 5, stride=1, padding=2)[0]
    if how == 'swap':  # real content from another episode at the same place (no augmentation makes this)
        source = other
    elif how == 'mean':
        source = image.mean((1, 2), keepdim=True).expand_as(image)
    else:
        source = blurred(image)
    return torch.lerp(image, source, alpha)


def control_masks(protected, count, generator, max_overlap=0.1, tries=200):
    """Copies of the protected mask translated (no wrap) to places it barely overlaps itself."""
    height, width = protected.shape
    area = protected.sum().item()
    ys, xs = torch.nonzero(protected, as_tuple=True)
    out = []
    for _ in range(tries):
        if len(out) == count or area == 0:
            break
        dy = int(torch.randint(-height + 1, height, (), generator=generator))
        dx = int(torch.randint(-width + 1, width, (), generator=generator))
        y, x = ys + dy, xs + dx
        keep = (y >= 0) & (y < height) & (x >= 0) & (x < width)
        if keep.sum() < 0.8 * area:
            continue
        moved = torch.zeros_like(protected)
        moved[y[keep], x[keep]] = True
        if (moved & protected).sum() <= max_overlap * area:
            out.append(moved)
    return out


def variants(image, masks, protected, controls, how, generator, other=None):
    """Return {name: list of perturbed images}; the original is under 'base'."""
    out = {'base': [image], 'protected': [fill(image, protected, how, other)],
           'control': [fill(image, m, how, other) for m in controls]}
    for name in ('garment', 'body', 'gripper'):
        out[name] = [fill(image, masks[name], how, other)]
    background = ~(masks['garment'] | masks['body'] | masks['robot'])
    state = torch.get_rng_state()
    torch.manual_seed(int(torch.randint(0, 2 ** 31 - 1, (), generator=generator)))
    color = random_color((0.0, 1.0), (0.15, 0.95))
    torch.set_rng_state(state)
    out['background'] = [recolor(image, background, color, MaskAugmentConfig())]
    out['color'] = [TF.adjust_hue(TF.adjust_brightness(image, 0.7), 0.05)]
    out['whole'] = [fill(image, torch.ones_like(protected), how, other)]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ckpt', type=Path, nargs='+', required=True)
    parser.add_argument('--dataset_dir', type=Path, required=True)
    parser.add_argument('--split', default='test')
    parser.add_argument('--episodes', type=int, nargs='*', help='Episode indices (default: all)')
    parser.add_argument('--stride', type=int, default=5, help='Evaluate every n-th frame')
    parser.add_argument('--horizon', type=int, default=10, help='Predicted actions compared (from the chunk start)')
    parser.add_argument('--controls', type=int, default=3, help='Control placements per frame')
    parser.add_argument('--fill', choices=['blur', 'mean', 'swap'], default='blur',
                        help='blur/mean resemble the C-2 erasing fills; swap pastes the same place from another '
                             'episode (real content no augmentation produces), a fairer test for C-2 models')
    parser.add_argument('--batch', type=int, default=16, help='Frames per forward pass (x about 10 variants)')
    parser.add_argument('--out', type=Path, default=Path('output/sensitivity_eval'))
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    split = args.dataset_dir / args.split
    images = np.load(split / 'camera_right.npy', mmap_mode='r')
    states = np.load(split / 'robot_states.npy', mmap_mode='r')
    lengths = np.diff(np.load(split / 'episode_end.npy'), prepend=0)
    regions = {}
    for name, suffix in REGION_FILES.items():
        path = split / f'camera_right_{suffix}.packbits.npy'
        if not path.is_file():
            raise SystemExit(f'{path} is missing (needs sock, foot, robot and gripper masks)')
        regions[name] = np.load(path, mmap_mode='r')
    names = None
    if (split / 'episodes.csv').is_file():
        names = [r['episode'] for r in csv.DictReader((split / 'episodes.csv').open())]
    episodes = args.episodes if args.episodes is not None else list(range(len(lengths)))
    args.out.mkdir(parents=True, exist_ok=True)
    width = images.shape[3]

    rows = []
    for ckpt_index, ckpt in enumerate(args.ckpt):
        tag = f'{ckpt.parent.parent.name}/{ckpt.parent.name}/{ckpt.stem}'
        model, config, _ = load_policy(ckpt, args.device)
        if config.get('image_mode', 'rgb') != 'rgb':
            raise SystemExit(f'{ckpt}: sensitivity_eval expects an RGB checkpoint')
        with np.load(ckpt.with_name('dataset_stats.npz')) as stats:
            stats = {k: stats[k].astype(np.float32) for k in ('qpos_mean', 'qpos_std', 'action_mean', 'action_std')}
        horizon = min(args.horizon, config['policy_config']['num_queries'])
        for k, ep in enumerate(episodes):
            length = int(lengths[ep])
            frames = np.arange(0, length - 1, args.stride)
            labels = phases(np.asarray(states[ep, :length]))
            for b in range(0, len(frames), args.batch):
                ts = frames[b:b + args.batch]
                batch_images, owners, kinds = [], [], []
                for i, t in enumerate(ts):
                    generator = torch.Generator().manual_seed(int(ep) * 100003 + int(t))
                    image = torch.from_numpy(np.asarray(images[ep, t])).permute(2, 0, 1).float().div(255)
                    masks = {n: unpack(regions[n][ep, t], width) for n in regions}
                    masks = {n: torch.from_numpy(m) for n, m in masks.items()}
                    protected = protected_region(masks)
                    controls = control_masks(protected, args.controls, generator)
                    other = None
                    if args.fill == 'swap':  # another episode of the split, same relative time
                        ep2 = int((ep + 1 + torch.randint(0, len(lengths) - 1, (), generator=generator)) % len(lengths))
                        t2 = min(int(t * lengths[ep2] / length), int(lengths[ep2]) - 1)
                        other = torch.from_numpy(np.asarray(images[ep2, t2])).permute(2, 0, 1).float().div(255)
                    for name, imgs in variants(image, masks, protected, controls, args.fill, generator, other).items():
                        batch_images += imgs
                        owners += [i] * len(imgs)
                        kinds += [name] * len(imgs)
                    if ckpt_index == 0 and k == 0 and b == 0 and i == len(ts) // 2:
                        shown = variants(image, masks, protected, controls, args.fill,
                                         torch.Generator().manual_seed(int(ep) * 100003 + int(t)), other)
                        tiles = [shown[n][0] if shown[n] else torch.zeros_like(image) for n in ('base', *PERTURBATIONS)]
                        tiles += [torch.zeros_like(image)] * (-len(tiles) % 3)
                        sheet = torch.cat([torch.cat(tiles[i:i + 3], 2) for i in range(0, len(tiles), 3)], 1)
                        cv2.imwrite(str(args.out / 'perturbations.jpg'),
                                    cv2.cvtColor((sheet.permute(1, 2, 0).numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
                qpos = (np.asarray(states[ep, ts]) - stats['qpos_mean']) / stats['qpos_std']
                qpos = torch.as_tensor(qpos, dtype=torch.float32, device=args.device)[owners]
                image = torch.stack(batch_images).to(args.device)[:, None]
                with torch.inference_mode():
                    chunk = model(qpos, image)[:, :horizon, :].cpu().numpy()
                actions = chunk * stats['action_std'] + stats['action_mean']
                arms = np.rad2deg(actions[..., ARMS])  # (variants, horizon, 14)
                for i, t in enumerate(ts):
                    idx = [j for j, o in enumerate(owners) if o == i]
                    by_kind = {}
                    for j in idx:
                        by_kind.setdefault(kinds[j], []).append(arms[j])
                    base = by_kind['base'][0]
                    steps = min(horizon, length - 1 - int(t))
                    truth = np.rad2deg(np.asarray(states[ep, t + 1:t + 1 + steps])[:, ARMS])
                    row = {'checkpoint': tag, 'episode': names[ep] if names else ep, 'frame': int(t),
                           'phase': labels[t], 'protected_area': round(float(protected_region(
                               {n: torch.from_numpy(unpack(regions[n][ep, t], width)) for n in regions}).float().mean()), 4),
                           'base_err_deg': round(float(np.abs(base[:steps] - truth).mean()), 4)}
                    for name in PERTURBATIONS:
                        outs = by_kind.get(name, [])
                        if not outs:
                            row[f'{name}_delta_deg'] = row[f'{name}_err_deg'] = ''
                            continue
                        row[f'{name}_delta_deg'] = round(float(np.mean([np.abs(o - base).mean() for o in outs])), 4)
                        row[f'{name}_err_deg'] = round(float(np.mean([np.abs(o[:steps] - truth).mean() for o in outs])), 4)
                    rows.append(row)
            print(f'{tag} [{k + 1}/{len(episodes)}]', flush=True)
        del model
        torch.cuda.empty_cache()

    with (args.out / 'per_frame.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = ['protected_area', 'base_err_deg', *[f'{p}_{m}' for p in PERTURBATIONS for m in ('delta_deg', 'err_deg')]]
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
            paired = [(float(r['protected_delta_deg']), float(r['control_delta_deg'])) for r in part
                      if r['control_delta_deg'] != '']
            entry['selectivity'] = (round(sum(p for p, _ in paired) / max(sum(c for _, c in paired), 1e-8), 3)
                                    if paired else '')
            summary.append(entry)
    with (args.out / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for entry in summary:
        if entry['phase'] == 'all':
            print({k: entry[k] for k in ('checkpoint', 'base_err_deg', 'protected_delta_deg', 'control_delta_deg',
                                         'selectivity', 'background_delta_deg', 'color_delta_deg', 'whole_delta_deg')})
    print(f'Wrote {args.out}/per_frame.csv, summary.csv, perturbations.jpg')


if __name__ == '__main__':
    main()
