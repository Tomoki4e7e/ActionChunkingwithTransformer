#!/bin/bash
cd /home/airec/catkin_ws/src/inoue/ActionChunkingwithTransformer
PY=/home/airec/anaconda3/envs/env_inoue/bin/python; LOCK=analysis/progress_act/out/.eval.lock
r() { flock $LOCK env OMP_NUM_THREADS=3 systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 $PY -W ignore "$@" 2>&1 | grep -v "param\|KL\|^selfclose [0-9]\|^rollout [0-9]"; }
echo "== arm_motion"; r analysis/modality_gate/arm_motion.py m12b=log/sock_v4/off_nogeom_noattn_armweight/20261223_1148_49/policy_epoch_16000_seed_0.ckpt
echo "== openloop"; r analysis/modality_gate/reopen_timing.py openloop "m4=log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt" "m12b=log/sock_v4/off_nogeom_noattn_armweight/20261223_1148_49/policy_epoch_16000_seed_0.ckpt"
echo "== T"; r analysis/modality_gate/agg_compare.py log/sock_v4/off_nogeom_noattn_armweight/20261223_1148_49/policy_epoch_16000_seed_0.ckpt m12b T raw,plain,ref
echo done
