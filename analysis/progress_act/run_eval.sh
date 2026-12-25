#!/usr/bin/env bash
# All offline evaluations of one checkpoint: run_eval.sh <checkpoint | off> <name>
cd "$(dirname -- "$0")/../.."; export OMP_NUM_THREADS=3
modes="rollout demos reach"; [[ $1 != off && -d $(dirname "$1")/residual_tactile ]] && modes="$modes inject"
for m in $modes; do echo "== $2 $m"; systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 /home/airec/anaconda3/envs/env_inoue/bin/python -W ignore analysis/progress_act/evaluate.py $m "$1" $2 2>&1 | grep -v "param\|KL"; done
