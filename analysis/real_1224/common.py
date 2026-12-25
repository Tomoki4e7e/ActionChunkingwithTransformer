"""Run list and loaders for the 2026-12-24 real-robot trials of (4) (50 runs, 5 positions)."""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '2')
import json, re
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; ONLINE = ROOT / 'output/online'; OUT = Path(__file__).resolve().parent / 'out'
def runs():
    r = [p for g in ('eval_m4r2bin_m4r2_trial_*',) for p in ONLINE.glob(g)]
    return sorted(r, key=lambda p: json.loads((p / 'run.json').read_text())['started'])
def meta(p):
    m = json.loads((p / 'run.json').read_text())
    m['model'] = 'm13' if 'handsplit' in m['ckpt_path'] else 'm4'
    m['cfg'] = 'r2' if m['gripper_agg_weight'] else 'plain'
    m['pos'] = float(re.search(r'_([0-9.]+)cm', p.name).group(1))
    return m
def load(p): return pd.read_csv(p / 'inference.csv')
