"""Generate missing sock/foot masks (default dataset: v4) with the same SAM 2 camera tracker used online.

Prompts come from an already-masked episode of the same sock condition: the reference
whose start frame looks most like the target's start frame. Positive points are the deepest
interior points of each reference mask, negatives are the deepest points of the other object.

  generate:  python src/generate_sock_masks.py
  validate:  python src/generate_sock_masks.py --validate 6   (re-mask masked episodes, report IoU)
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OBJECTS = {'sock': 1, 'foot': 2}
THUMB = (80, 60)


def episodes(key):
    splits = yaml.safe_load((ROOT / 'dataset/raw_data/dataset_Inoue.yaml').read_text())[key]
    for split, rows in splits.items():
        for name, span in rows.items():
            yield split, name, span['start'], span['end']


def condition(name):
    return name.split('_sock_')[1]


def has_masks(folder, start, end):
    return all((folder / 'camera_right_mask' / f'{obj}_mask' / f'{t}.png').is_file()
               for obj in OBJECTS for t in (start, end - 1))


def thumb(folder, frame):
    image = cv2.imread(str(folder / 'camera_right' / f'{frame}.png'), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(image, THUMB, interpolation=cv2.INTER_AREA).astype(np.float32)


def read_mask(folder, obj, frame):
    return cv2.imread(str(folder / 'camera_right_mask' / f'{obj}_mask' / f'{frame}.png'), cv2.IMREAD_GRAYSCALE) > 0


def deep_points(mask, count):
    """Interior points far from the boundary and from each other."""
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    points = []
    for _ in range(count):
        y, x = np.unravel_index(np.argmax(dist), dist.shape)
        if dist[y, x] <= 2:
            break
        points.append((float(x), float(y)))
        cv2.circle(dist, (int(x), int(y)), int(max(dist[y, x] * 1.5, 15)), 0, -1)
    if not points:
        raise ValueError('Reference mask is too small for prompting')
    return points


def prompts(ref_folder, ref_start):
    masks = {obj: read_mask(ref_folder, obj, ref_start) for obj in OBJECTS}
    result = {}
    for obj in OBJECTS:
        other = next(o for o in OBJECTS if o != obj)
        pos, neg = deep_points(masks[obj], 3), deep_points(masks[other], 2)
        result[obj] = (np.array(pos + neg, np.float32), np.array([1] * len(pos) + [0] * len(neg), np.int32))
    return result, masks


def build_predictor(root, config, checkpoint, device='cuda:0'):
    sys.path[:0] = [str(root), str(root / 'sam2')]
    from sam2.build_sam import build_sam2_camera_predictor
    import sam2.modeling.sam.transformer as sam_transformer
    # SAM 2 enables only the flash kernel on new GPUs; fall back when it rejects the inputs.
    sam_transformer.MATH_KERNEL_ON = True
    sam_transformer.OLD_GPU = True
    if device == 'cpu':
        # SAM 2 hardcodes .cuda() in its memory attention; make it a no-op for CPU-only checks.
        torch.Tensor.cuda = lambda self, *args, **kwargs: self
    else:
        torch.cuda.set_device(torch.device(device))
    return build_sam2_camera_predictor(config, str(checkpoint), device=device)


@torch.inference_mode()
def track(predictor, folder, start, end, prompt, threshold, objects=OBJECTS, frames=None, load=None):
    """Yield (frame, {obj: bool mask}) for frames start..end-1, or for `frames` in the given order
    (e.g. reversed to track backward); the prompt applies to the first frame of the sequence.
    load(t) -> BGR image replaces reading folder/camera_right/{t}.png (e.g. frames held in memory)."""
    frames = list(range(start, end) if frames is None else frames)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    predictor.frame_idx = 0  # load_first_frame resets the state but not this counter (reset_state has an ipdb trap).
    with torch.autocast('cuda', dtype=dtype):
        for t in frames:
            bgr = load(t) if load is not None else cv2.imread(str(folder / 'camera_right' / f'{t}.png'), cv2.IMREAD_COLOR)
            if t == frames[0]:
                predictor.load_first_frame(bgr)
                for obj, obj_id in objects.items():
                    points, labels = prompt[obj]
                    _, ids, logits = predictor.add_new_points(frame_idx=0, obj_id=obj_id, points=points, labels=labels)
            else:
                ids, logits = predictor.track(bgr)
            masks = (logits[:, 0] > threshold).cpu().numpy()
            by_id = dict(zip(ids, masks))
            yield t, {obj: by_id[obj_id] for obj, obj_id in objects.items()}


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


def overlay(folder, frame, masks):
    bgr = cv2.imread(str(folder / 'camera_right' / f'{frame}.png'), cv2.IMREAD_COLOR)
    view = bgr.copy()
    view[masks['sock']] = (0, 0, 255)
    view[masks['foot']] = (0, 255, 0)
    out = cv2.addWeighted(bgr, 0.55, view, 0.45, 0)
    out = cv2.resize(out, (320, 240), interpolation=cv2.INTER_AREA)
    cv2.putText(out, str(frame), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset-key', default='sock_regrasping_dataset_v4',
                        help='Key in dataset_Inoue.yaml and folder under dataset/raw_data')
    parser.add_argument('--sam2-root', type=Path, default=ROOT.parents[1] / 'ShareSet/sam2_realtime')
    parser.add_argument('--sam2-config', default='sam2_hiera_s.yaml')
    parser.add_argument('--sam2-checkpoint', type=Path)
    parser.add_argument('--threshold', type=float, default=0.2, help='Logit threshold, as in rt_control_ACT_xela_mask')
    parser.add_argument('--validate', type=int, default=0, metavar='N',
                        help='Re-mask N already-masked episodes (one reference excluded: itself) and report IoU')
    parser.add_argument('--report', type=Path, help='Default: output/mask_generation_<version>')
    parser.add_argument('--only', nargs='*', help='Restrict to these episode names')
    parser.add_argument('--ref-candidates', type=int, default=5, help='References tried per episode')
    parser.add_argument('--redo', nargs='+', metavar='EPISODE',
                        help='Regenerate masks this script made earlier (listed in generate/summary.csv)')
    args = parser.parse_args()
    args.report = args.report or ROOT / 'output' / f"mask_generation_{args.dataset_key.rsplit('_', 1)[-1]}"

    raw = ROOT / 'dataset/raw_data' / args.dataset_key
    all_eps = [(s, n, a, b, raw / s / n) for s, n, a, b in episodes(args.dataset_key)]
    refs = [e for e in all_eps if has_masks(e[4], e[2], e[3])]
    ref_thumbs = {e[1]: thumb(e[4], e[2]) for e in refs}
    if args.validate:
        rng = np.random.default_rng(0)
        by_cond = {}
        for e in refs:
            by_cond.setdefault(condition(e[1]), []).append(e)
        picks = [rng.choice(len(v)) for v in by_cond.values()]
        targets = [v[i] for v, i in zip(by_cond.values(), picks)]
        targets = (targets + [e for e in refs if e not in targets])[:args.validate]
    elif args.redo:
        made = {r['episode'] for r in csv.DictReader((args.report / 'generate/summary.csv').open())}
        unknown = set(args.redo) - made
        if unknown:
            raise SystemExit(f'Refusing to overwrite masks not generated by this script: {sorted(unknown)}')
        targets = [e for e in all_eps if e[1] in args.redo]
        refs = [e for e in refs if e[1] not in made]  # Only original masks serve as references.
    else:
        targets = [e for e in all_eps if not has_masks(e[4], e[2], e[3])]
    if args.only:
        targets = [e for e in targets if e[1] in args.only]
    print(f'{len(refs)} masked references, {len(targets)} targets ({"validate" if args.validate else "generate"})', flush=True)

    predictor = build_predictor(args.sam2_root.resolve(), args.sam2_config,
                                args.sam2_checkpoint or args.sam2_root / 'checkpoints/sam2_hiera_small.pt')
    report_dir = args.report / ('validate' if args.validate else 'generate')
    (report_dir / 'sheets').mkdir(parents=True, exist_ok=True)
    rows = []
    for k, (split, name, start, end, folder) in enumerate(targets):
        target_thumb = thumb(folder, start)
        candidates = [e for e in refs if condition(e[1]) == condition(name) and e[1] != name] or \
                     [e for e in refs if e[1] != name]
        candidates.sort(key=lambda e: float(np.mean((ref_thumbs[e[1]] - target_thumb) ** 2)))
        # Try the most similar references; keep the prompt whose start-frame result best matches its reference.
        best = None
        for cand in candidates[:args.ref_candidates]:
            cand_prompt, cand_masks = prompts(cand[4], cand[2])
            _, masks = next(track(predictor, folder, start, start + 1, cand_prompt, args.threshold))
            score = min(iou(masks[obj], cand_masks[obj]) for obj in OBJECTS)
            if best is None or score > best[0]:
                best = (score, cand, cand_prompt, cand_masks)
        _, ref, prompt, ref_masks = best

        staging = folder / 'camera_right_mask.generating'
        if not args.validate:
            shutil.rmtree(staging, ignore_errors=True)
            for obj in OBJECTS:
                (staging / f'{obj}_mask').mkdir(parents=True)
        areas = {obj: [] for obj in OBJECTS}
        ious = {obj: [] for obj in OBJECTS}
        sheet_frames = set(np.linspace(start, end - 1, 8).astype(int).tolist())
        tiles = []
        first = None
        for t, masks in track(predictor, folder, start, end, prompt, args.threshold):
            if first is None:
                first = {obj: iou(masks[obj], ref_masks[obj]) for obj in OBJECTS}
            for obj in OBJECTS:
                areas[obj].append(float(masks[obj].mean()))
                if args.validate:
                    ious[obj].append(iou(masks[obj], read_mask(folder, obj, t)))
                else:
                    # Same format as the existing masks: 1-bit PNG at camera resolution.
                    Image.fromarray(masks[obj]).save(staging / f'{obj}_mask' / f'{t}.png')
            if t in sheet_frames:
                tiles.append(overlay(folder, t, masks))
        sheet = np.concatenate([np.concatenate(tiles[:4], 1), np.concatenate(tiles[4:8], 1)], 0)
        cv2.imwrite(str(report_dir / 'sheets' / f'{name}.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not args.validate:
            final = folder / 'camera_right_mask'
            if final.exists():
                if not args.redo:
                    raise FileExistsError(final)
                shutil.rmtree(final)
            staging.rename(final)
        row = {'split': split, 'episode': name, 'frames': end - start, 'reference': ref[1]}
        for obj in OBJECTS:
            a = np.array(areas[obj])
            row[f'{obj}_start_iou_vs_ref'] = round(first[obj], 3)
            row[f'{obj}_empty_frames'] = int((a == 0).sum())
            row[f'{obj}_max_area_jump'] = round(float(np.max(np.abs(np.diff(a)) / np.maximum(a[:-1], 1e-4))) if len(a) > 1 else 0., 3)
            if args.validate:
                row[f'{obj}_mean_iou'] = round(float(np.mean(ious[obj])), 3)
                row[f'{obj}_p05_iou'] = round(float(np.percentile(ious[obj], 5)), 3)
        rows.append(row)
        print(f'[{k + 1}/{len(targets)}]', row, flush=True)

    if args.redo:
        redone = {r['episode']: r for r in rows}
        old = list(csv.DictReader((report_dir / 'summary.csv').open()))
        rows = [redone.get(r['episode'], r) for r in old]
    with (report_dir / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {report_dir / "summary.csv"}')


if __name__ == '__main__':
    main()
