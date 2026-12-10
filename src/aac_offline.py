"""Calibrate and replay XELA AAC on recorded trajectories without ROS."""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from aac_inference import add_aac_options
from adaptive_chunking import joint_motion_magnitude, parse_groups
from image_input import ACTIVE_CHANNELS
from rt_control_ACT_xela import ChunkPolicy
from utils import episode_lengths


class RecordedPolicy(ChunkPolicy):
    # Recorded camera arrays already contain the checkpoint's RGB/mask/depth representation.
    image_modes = tuple(ACTIVE_CHANNELS)


def recording(args):
    config = yaml.safe_load(args.ckpt_path.with_name('config.yaml').read_text())
    if config['state_dim'] != 216 or config['camera_names'] != ['camera_right']:
        raise ValueError('Expected XELA robot_states and camera_right')
    split = Path(config['dataset_dir']) / args.split
    states = np.load(split / 'robot_states.npy', mmap_mode='r')
    if states.shape[-1] != 216:
        raise ValueError(f'{split}: expected 216 state channels')
    return config, split, states, episode_lengths(split, states)


def calibrate(args):
    config, split, states, lengths = recording(args)
    horizon = config['num_queries']
    if not 1 <= args.h_ref <= horizon:
        raise ValueError('h-ref must be within the checkpoint horizon')
    groups = parse_groups(config.get('adaptive_chunking', {}).get('motion_groups'))
    with np.load(args.ckpt_path.with_name('dataset_stats.npz')) as stats:
        mean, std = stats['action_mean'], stats['action_std']
    curves = []
    trajectories = [torch.from_numpy((episode[:n] - mean) / std) for episode, n in zip(states, lengths)]
    for h in range(1, horizon + 1):
        magnitudes = []
        for q in trajectories:
            if len(q) > h:
                magnitudes.append(joint_motion_magnitude(q[h:], q[:-h], groups).numpy())
        if not magnitudes:
            raise ValueError(f'No recorded transition for h={h}')
        values = np.concatenate(magnitudes)
        if not np.isfinite(values).all():
            raise ValueError(f'Nonfinite calibration data at h={h}')
        curves.append(np.quantile(values, [.25, .5, .75]))
    curves = np.asarray(curves)
    alpha = curves[args.h_ref - 1, 1]
    args.output.mkdir(parents=True, exist_ok=True)
    result = dict(checkpoint=str(args.ckpt_path), split=str(split), episodes=len(lengths),
                  h_ref=args.h_ref, motion_alpha=alpha, motion_groups=[g.__dict__ for g in groups],
                  quartiles_by_h=curves.tolist())
    (args.output / 'calibration.json').write_text(json.dumps(result, indent=2))
    fig, ax = plt.subplots()
    x = np.arange(1, horizon + 1)
    ax.fill_between(x, curves[:, 0], curves[:, 2], alpha=.25, label='25–75%')
    ax.plot(x, curves[:, 1], label='Median')
    ax.scatter(args.h_ref, alpha, label='Selected threshold')
    ax.set(xlabel='Future horizon (steps)', ylabel='Normalized joint displacement')
    ax.legend()
    fig.savefig(args.output / 'calibration.png', bbox_inches='tight')
    plt.close(fig)
    print(f'h_ref={args.h_ref}, motion_alpha={alpha:.8g} ({len(lengths)} episodes)')


def plot_log(path, output, event_index=0):
    events = [json.loads(line) for line in path.read_text().splitlines()]
    replans = [e for e in events if e['event'] == 'replan']
    valid = [e for e in replans if 'step_entropy' in e]
    if not valid:
        raise ValueError('No successful AAC replans to plot')
    event = valid[event_index]
    fig, axes = plt.subplots(5, 1, figsize=(9, 12), constrained_layout=True)
    x = np.arange(1, len(event['step_entropy']) + 1)
    axes[0].plot(x, event['step_entropy'])
    axes[0].set(title=f"Episode {event['episode_id']} · query at step {event['timestep']}",
                ylabel='Step entropy (nats)')
    axes[1].plot(x, event['mean_entropy'])
    jump = int(np.argmax(event['entropy_diff'])) + 1 if len(x) > 1 else 1
    axes[1].scatter(jump, event['mean_entropy'][jump - 1], label='Largest increase follows')
    axes[1].set(ylabel='Prefix mean (nats)')
    axes[1].legend()
    axes[2].plot(x, event['motion_magnitude'])
    if event['motion_alpha'] is not None:
        axes[2].axhline(event['motion_alpha'], linestyle='--', label='Motion threshold')
        crossings = np.flatnonzero(np.asarray(event['motion_magnitude']) > event['motion_alpha'])
        if crossings.size:
            k = crossings[0]
            axes[2].scatter(k + 1, event['motion_magnitude'][k], label='First crossing')
        axes[2].legend()
    axes[2].set(xlabel='Future horizon (steps)', ylabel='Normalized displacement')
    axes[3].step([e['timestep'] for e in replans], [e['h_star'] for e in replans], where='post')
    axes[3].set(ylabel='Selected horizon')
    axes[4].plot([e['timestep'] for e in valid], [e['candidate_std_mean'] for e in valid], '.-')
    axes[4].set(xlabel='Recorded control step', ylabel='Mean joint std')
    fig.savefig(output)
    plt.close(fig)


@torch.inference_mode()
def replay(args):
    config, split, states, lengths = recording(args)
    images = np.load(split / 'camera_right.npy', mmap_mode='r')
    if images.shape[:2] != states.shape[:2]:
        raise ValueError('Recorded image and state axes must match')
    if not 0 <= args.episode < len(lengths):
        raise ValueError('Episode index is outside the split')
    device = 'cpu' if args.device < 0 else f'cuda:{args.device}'
    torch.manual_seed(args.seed)
    policy = RecordedPolicy(args.ckpt_path, device, args.adoption_length, args.temporal_agg,
                            args.temporal_agg_weight, args.temporal_agg_steps)
    args.output.mkdir(parents=True, exist_ok=True)
    if device != 'cpu':
        torch.cuda.reset_peak_memory_stats(device)
    policy.warmup()
    policy.configure_aac(args, f'{args.split}/{args.episode}')
    offsets, predictions, query_ms = [], [], []
    stop = lengths[args.episode] - 1  # each prediction is compared with a real t+1
    if args.steps is not None:
        stop = min(stop, args.steps)
    try:
        for t in range(stop):
            started = time.perf_counter()
            offset, action = policy.step(images[args.episode, t], states[args.episode, t], t)
            if offset == 0:
                query_ms.append((time.perf_counter() - started) * 1000)
            offsets.append(offset)
            predictions.append(action[:18])
            if args.pace_hz:
                time.sleep(max(0, 1 / args.pace_hz - (time.perf_counter() - started)))
    finally:
        if policy.aac is not None:
            policy.aac.close()
    error = np.abs(predictions - states[args.episode, 1:stop + 1, :18])
    summary = dict(checkpoint=str(args.ckpt_path), split=str(split), episode=args.episode, steps=int(stop),
                   seed=args.seed, device=device, mode=policy.aac.mode if policy.aac else 'off',
                   temporal_agg=args.temporal_agg, adoption_length=args.adoption_length,
                   query_wall_ms_median=float(np.median(query_ms)), query_wall_ms_max=max(query_ms),
                   query_steps=np.flatnonzero(np.asarray(offsets) == 0).tolist(),
                   arm_mae_rad=error[:, [*range(7), *range(9, 16)]].mean(),
                   finger_mae_m=error[:, [7, 16]].mean())
    if policy.aac and policy.aac.config.log_diagnostics:
        events = [json.loads(line) for line in (args.output / 'aac.jsonl').read_text().splitlines()]
        results = [e for e in events if e['event'] == 'replan']
        summary.update(shadow_busy=sum(e['event'] == 'shadow_busy' for e in events),
                       fallbacks=sum('fallback_reason' in e for e in results))
        for key in ('h_star', 'total_ms', 'candidate_std_mean', 'cuda_peak_allocated_bytes'):
            values = [e[key] for e in results if e.get(key) is not None]
            if values:
                summary[key] = dict(min=min(values), median=float(np.median(values)), max=max(values),
                                    p95=float(np.quantile(values, .95)))
        if any('step_entropy' in e for e in results):
            plot_log(args.output / 'aac.jsonl', args.output / 'diagnostics.png')
    np.savez(args.output / 'trajectory.npz', joint_predictions=predictions, chunk_offsets=offsets)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != 'query_steps'}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    calibration = sub.add_parser('calibrate')
    run = sub.add_parser('replay')
    for command, split in ((calibration, 'train'), (run, 'eval')):
        command.add_argument('--ckpt_path', type=Path, required=True)
        command.add_argument('--split', default=split, choices=('train', 'test', 'eval'))
        command.add_argument('--output', type=Path, required=True)
    calibration.add_argument('--h-ref', type=int, default=4)
    run.add_argument('--episode', type=int, default=0)
    run.add_argument('--steps', type=int)
    run.add_argument('--seed', type=int, default=1)
    run.add_argument('--device', type=int, default=-1)
    run.add_argument('--adoption_length', type=int, default=1)
    run.add_argument('--temporal-agg', action='store_true')
    run.add_argument('--temporal-agg-weight', type=float, default=.01)
    run.add_argument('--temporal-agg-steps', type=int, default=1)
    run.add_argument('--pace-hz', type=float, help='Replay at most this many steps/s (e.g. 10 for shadow)')
    add_aac_options(run)
    plot = sub.add_parser('plot')
    plot.add_argument('jsonl', type=Path)
    plot.add_argument('--output', type=Path, required=True)
    plot.add_argument('--event-index', type=int, default=0)
    args = parser.parse_args()
    if args.command == 'calibrate':
        calibrate(args)
    elif args.command == 'plot':
        plot_log(args.jsonl, args.output, args.event_index)
    else:
        if ((args.steps is not None and args.steps < 1) or
                (args.pace_hz is not None and (not np.isfinite(args.pace_hz) or args.pace_hz <= 0))):
            parser.error('steps and pace-hz must be positive')
        replay(args)


if __name__ == '__main__':
    main()
