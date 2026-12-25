#!/bin/bash
# stage 1 full run: fit then evaluate, memory-capped, 3 CPU threads
cd "$(dirname "$0")/../.."
R="systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 env OMP_NUM_THREADS=3 /home/airec/anaconda3/envs/env_inoue/bin/python analysis/modality_gate/stage1.py"
$R fit && $R evaluate
