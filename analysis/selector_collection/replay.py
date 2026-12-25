"""Runs src/rt_control_ACT_collect.py's real loop on recorded frames: fake ROS and fake commands, nothing can reach the robot.
  replay.py identity         average only (--vary-prob 0) on the recorded ④ runs: sent command == logged command?
  replay.py varied SEED OUT  one seed per plain ④ run with varied blocks -> OUT/<run>/ (inputs for check_run.py and tests of the log)
  replay.py timing           two runs of 600 steps at the real 10 Hz: work and saving time per step"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '4')
import json, re, shutil, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; ONLINE = ROOT / 'output/online'
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'analysis/offline_selector')]
from base import guard
import rt_control_ACT_collect as col
import rt_control_ACT_xela as xela
CK = ROOT / 'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt'
PLAIN = sorted(p.name for p in ONLINE.glob('eval_m4bin_*'))


class Rate:
    def __init__(s, hz, real): s.dt, s.real, s.next = 1 / hz, real, time.monotonic()
    def sleep(s):
        if not s.real: return
        s.next = max(s.next + s.dt, time.monotonic()); time.sleep(max(0, s.next - time.monotonic()))


class Ros:
    """only what collect_steps uses"""
    def __init__(s, real=False, quiet=True): s.real, s.quiet = real, quiet; s.lines = []
    def Rate(s, hz): return Rate(hz, s.real)
    def is_shutdown(s): return False
    def loginfo(s, m): s.lines.append(m); s.quiet or print(m)
    logwarn = loginfo
    def logwarn_throttle(s, _, m): s.loginfo(m)


class Commands:
    """records instead of publishing; limits wide open like ToroboCommands without a URDF, mimic = half the width (URDF multiplier)"""
    lower, upper = np.full(18, -10.), np.full(18, 10.)
    def __init__(s, mimic): s.sent, s.mimic = [], mimic
    def send(s, target):
        t = target.copy()
        for i in (8, 17): t[i] = t[i - 1] * s.mimic
        s.sent.append(t); return t


class Recorded:
    """Observations.snapshot from raw_state.csv + inputs/*.png, stamped 'now'"""
    def __init__(s, run):
        s.raw = pd.read_csv(run / 'raw_state.csv', float_precision='round_trip').to_numpy(float); s.run, s.i = run, 0
    def snapshot(s, now, max_age, last):
        if s.i >= len(s.raw): raise EOFError
        r = s.raw[s.i]; s.i += 1; step = int(r[0])
        rgb = np.asarray(Image.open(s.run / 'inputs' / f'{max(step, 0):06d}.png').convert('RGB'))
        return (now, now, rgb, r[2:20], r[20:38], r[38:218]), None


def logged(run):
    d = pd.read_csv(run / 'inference.csv', float_precision='round_trip'); return d[list(xela.JOINT_NAMES)].to_numpy(float), d


def play(policy, run, out, prob, seed, real=False, steps=None):
    guard(); C, d = logged(run); policy.reset()
    args = col.parse_args(['--ckpt_path', str(CK), '--selector-seed', str(seed), '--vary-prob', str(prob), '--steps', str(steps or len(C)), '--output', str(out), '--execute'])      # the sender is the fake Commands above
    com = Commands(np.nanmedian(C[C[:, 7] > .01, 8] / C[C[:, 7] > .01, 7])); ros = Ros(real)
    try: col.collect_steps(ros, args, policy, Recorded(run), com, keys=NoKeys())
    except EOFError: pass
    return C, np.array(com.sent), ros


class NoKeys(col.Keys):
    usable = False


if __name__ == '__main__':
    mode = sys.argv[1]; torch.set_num_threads(4); guard()
    assert col.digest(CK) == col.CKPT_SHA256
    pol = col.CandidatePolicy(CK, 'cuda:0', 1, True, .01, 1); pol.warmup()
    base = xela.ChunkPolicy(CK, 'cuda:0', 1, True, .01, 1); base.warmup()
    tmp = Path(os.environ.get('TMP_REPLAY', HERE / 'out/tmp')); tmp.mkdir(parents=True, exist_ok=True)
    if mode == 'identity':
        rows = []
        for name in PLAIN:
            shutil.rmtree(tmp / name, ignore_errors=True); C, X, _ = play(pol, ONLINE / name, tmp / name, 0, 0)
            # the unchanged classes on the same frames, without this loop
            base.reset(); g = xela.BinaryGrippers(); _, d = logged(ONLINE / name); S = d[[f'observed_{i}' for i in range(216)]].to_numpy(float); B = []
            for t in range(len(S)):
                _, a = base.step(np.asarray(Image.open(ONLINE / name / 'inputs' / f'{t:06d}.png').convert('RGB')), S[t], t); B.append(g.apply(a[:18], S[t])[0])
            B = np.array(B); k = np.r_[0:8, 9:17]; s = pd.read_csv(tmp / name / 'selector.csv'); S2 = pd.read_csv(tmp / name / 'inference.csv', float_precision='round_trip')[[f'observed_{i}' for i in range(216)]].to_numpy(float); A = col.ARMS
            rows.append(dict(run=name, steps=len(C), sent=len(X), bit_equal_to_unchanged=np.array_equal(X[:, k], B[:, k]), state_bit_equal=np.array_equal(S, S2), max_arm_deg_vs_log=np.rad2deg(np.abs(X - C)[:, A]).max(),
                             max_width_mm_vs_log=1000 * np.abs(X - C)[:, [7, 16]].max(), mimic_mm=1000 * np.abs(X - C)[:, [8, 17]].max(), steps_not_bit_equal_to_log=int((X[:, k] != C[:, k]).any(1).sum()), limits_active=int((s[['arm_limited', 'step_capped', 'range_limited', 'held']] != 0).any(axis=1).sum())))
            shutil.rmtree(tmp / name)
            print(rows[-1], flush=True)
        r = pd.DataFrame(rows); r.to_csv(HERE / 'out/identity.csv', index=False)
        print(r.to_string(index=False))
    elif mode == 'varied':
        seed, out = int(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(PLAIN): shutil.rmtree(out / name, ignore_errors=True); play(pol, ONLINE / name, out / name, .3, seed + i); print(name, flush=True)
    elif mode == 'timing':
        rows = []
        for i, name in enumerate(['eval_m4bin_normal_10cm_01', 'eval_m4bin_normal_15cm_02']):
            shutil.rmtree(tmp / name, ignore_errors=True); play(pol, ONLINE / name, tmp / name, .3, i, True, 600); s = pd.read_csv(tmp / name / 'selector.csv')
            tot = s.work_ms[:-1].to_numpy() + s.last_log_ms[1:].to_numpy(); q = lambda x: '%.1f / %.1f / %.1f' % (np.median(x), np.percentile(x, 99), x.max())
            rows.append(dict(run=name, steps=len(s), inference=q(s.inference_ms), until_sent=q(s.work_ms), saving=q(s.last_log_ms[1:]), total=q(tot), period_ms=q(1000 * np.diff(s.monotonic_s)), mb=sum(f.stat().st_size for f in (tmp / name).rglob('*')) / 2**20)); shutil.rmtree(tmp / name)
        r = pd.DataFrame(rows); r.to_csv(HERE / 'out/timing.csv', index=False); print('ms: median / 99 % / max'); print(r.to_string(index=False))
