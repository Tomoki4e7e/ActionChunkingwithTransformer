#!/bin/bash
cd "$(dirname "$0")/../.."
R="systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 env OMP_NUM_THREADS=3 /home/airec/anaconda3/envs/env_inoue/bin/python analysis/modality_gate/pplus.py"
$R fit && $R evaluate
