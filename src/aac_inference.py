"""AAC options, per-query diagnostics and shadow execution for XELA ACT."""
import json
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import torch

from adaptive_chunking import AACConfig, select_adaptive_horizon


def add_aac_options(parser):
    parser.add_argument('--aac-mode', choices=('off', 'shadow', 'adaptive'),
                        help='Override adaptive_chunking in config.yaml (default off)')
    parser.add_argument('--aac-motion-alpha', type=float, help='Calibrated normalized displacement')
    parser.add_argument('--aac-entropy-only', action='store_true', help='Omit the motion lower bound')
    for name in ('num-samples', 'candidate-batch-size', 'min-chunk-size', 'max-chunk-size', 'fallback-h'):
        parser.add_argument(f'--aac-{name}', type=int)


def resolve_aac(settings, args, horizon, temporal):
    settings = dict(settings)
    mode = args.aac_mode
    if mode is None:
        if settings.get('shadow') and settings.get('enabled'):
            raise ValueError('Choose either shadow or adaptive execution')
        mode = 'shadow' if settings.get('shadow') else 'adaptive' if settings.get('enabled') else 'off'
    if mode == 'off':
        return mode, None
    if temporal and mode == 'adaptive':
        raise ValueError('Adaptive execution and temporal aggregation are mutually exclusive')
    for name in ('num_samples', 'candidate_batch_size', 'min_chunk_size', 'max_chunk_size',
                 'fallback_h', 'motion_alpha'):
        value = getattr(args, f'aac_{name}')
        if value is not None:
            settings[name] = value
    if args.aac_entropy_only:
        settings['use_motion_constraint'] = False
    return mode, AACConfig.from_settings(horizon, settings)


class AACInference:
    def __init__(self, mode, config, output, episode_id):
        self.mode = mode
        self.config = config
        self.episode_id = episode_id
        if mode == 'shadow' and not config.log_diagnostics:
            raise ValueError('Shadow mode requires log_diagnostics=true')
        output.mkdir(parents=True, exist_ok=True)
        self.log = (output / 'aac.jsonl').open('x') if config.log_diagnostics else None
        self.lock = threading.Lock()
        self.worker = ThreadPoolExecutor(max_workers=1) if mode == 'shadow' else None
        self.pending = None
        self._write(dict(event='config', mode=mode, **asdict(config)))

    def _write(self, data):
        if self.log is None:
            return
        with self.lock:
            self.log.write(json.dumps(dict(episode_id=self.episode_id, **data), allow_nan=False) + '\n')
            self.log.flush()

    def warmup(self, policy, qpos, image, reference):
        """Initialize the candidate batch and linear algebra kernels before consuming live inputs."""
        if self.worker is None:
            self._warmup(policy, qpos, image, reference)
        else:
            self.worker.submit(self._warmup, policy, qpos, image, reference).result()

    @torch.inference_mode()
    def _warmup(self, policy, qpos, image, reference):
        devices = [qpos.device] if qpos.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            started = time.perf_counter()
            nominal = policy.predict_chunk(qpos, image)[0]
            if qpos.is_cuda:
                torch.cuda.current_stream(qpos.device).synchronize()
            nominal_ms = (time.perf_counter() - started) * 1000
            self._measure(policy, qpos, image, reference, nominal, None, started, nominal_ms, event='warmup')

    @torch.inference_mode()
    def query(self, policy, qpos, image, reference, timestep, fixed_length):
        started = time.perf_counter()
        nominal = policy.predict_chunk(qpos, image)[0]
        raw = nominal.cpu().numpy()
        if not nominal.isfinite().all() or nominal.shape != (self.config.horizon, 216):
            raise ValueError('Nonfinite or unexpected nominal ACT prediction')
        nominal_ms = (time.perf_counter() - started) * 1000
        inputs = (policy, qpos, image, reference, nominal, timestep, started, nominal_ms)
        if self.worker is None:
            return raw, self._measure(*inputs)
        # Keep at most one snapshot. Sampling cannot hold up the baseline queue.
        if self.pending is None or self.pending.done():
            if self.pending is not None:
                self.pending.result()
            self.pending = self.worker.submit(self._measure, *inputs)
        else:
            self._write(dict(event='shadow_busy', timestep=timestep, nominal_ms=nominal_ms))
        return raw, fixed_length

    @torch.inference_mode()
    def _measure(self, policy, qpos, image, reference, nominal, timestep, started, nominal_ms, event='replan'):
        config = self.config
        begin = time.perf_counter()
        candidates = policy.sample_action_chunks(qpos, image, config.num_samples, config.candidate_batch_size)
        if candidates.is_cuda:
            torch.cuda.current_stream(candidates.device).synchronize()
        sampled = time.perf_counter()
        try:
            result = select_adaptive_horizon(candidates, nominal, reference, config)
        except (FloatingPointError, torch.linalg.LinAlgError) as error:
            warnings.warn(f'AAC using fallback_h={config.fallback_h}: {error}')
            result = dict(h_star=config.fallback_h, h_motion=None, h_entropy=None, fallback_reason=str(error))
        if result.get('candidate_std_mean', float('inf')) < config.collapse_threshold:
            warnings.warn('Low candidate joint standard deviation: inspect CVAE latent usage')
        data = {k: v.tolist() if isinstance(v, torch.Tensor) else v for k, v in result.items()}
        finished = time.perf_counter()
        self._write(dict(event=event, timestep=timestep, num_samples=config.num_samples,
                         motion_alpha=config.motion_alpha, covariance_eps=config.covariance_eps,
                         nominal_ms=nominal_ms, sampling_ms=(sampled - begin) * 1000,
                         calculation_ms=(finished - sampled) * 1000, total_ms=(finished - started) * 1000,
                         cuda_peak_allocated_bytes=(torch.cuda.max_memory_allocated(qpos.device)
                                                    if qpos.is_cuda else None), **data))
        return result['h_star']

    def close(self):
        try:
            if self.worker is not None:
                self.worker.shutdown(wait=True)
                if self.pending is not None:
                    self.pending.result()
        finally:
            if self.log is not None:
                self.log.close()
