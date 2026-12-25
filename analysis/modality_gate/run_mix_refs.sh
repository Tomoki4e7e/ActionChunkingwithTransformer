#!/bin/bash
# ④ / ⑬ references for the "mix" setting (README "⑭ secondary evaluations").
cd "$(dirname "$0")/../.."
L=log/sock_v4; PY=/home/airec/anaconda3/envs/env_inoue/bin/python
run() { OMP_NUM_THREADS=3 timeout 5400 systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 env "$@"; }
for pair in "m4_mix=$L/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt" "m13_mix=$L/off_nogeom_noattn_handsplit/20261223_0721_38/policy_epoch_16000_seed_0.ckpt"; do
  n=${pair%%=*}; c=${pair#*=}
  for t in hold vary; do flock analysis/progress_act/out/.eval.lock env TOUCH=$t OMP_NUM_THREADS=3 systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 $PY -W ignore analysis/modality_gate/agg_compare.py $c $n M14 mix; done
  flock analysis/progress_act/out/.eval.lock env OMP_NUM_THREADS=3 systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 $PY -W ignore analysis/modality_gate/agg_compare.py $c $n T mix
done
echo done
