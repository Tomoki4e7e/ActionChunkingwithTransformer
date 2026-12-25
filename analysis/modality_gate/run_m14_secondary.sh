#!/bin/bash
# After ⑭'s main evaluation (m14_intent.done): "mix" setting, stall check with lag, arm-motion metrics (README "⑭ secondary evaluations", "Arm-motion metrics").
cd "$(dirname "$0")/../.."
PY=/home/airec/anaconda3/envs/env_inoue/bin/python; LOCK=analysis/progress_act/out/.eval.lock
until [ -f analysis/progress_act/out/m14_intent.done ]; do sleep 120; done
while pgrep -f rt_control_ACT >/dev/null; do echo "robot controller running, waiting $(date +%T)"; sleep 300; done
c=$(ls log/sock_v4/off_nogeom_noattn_intent/*/policy_epoch_16000_seed_0.ckpt 2>/dev/null | tail -1); [ -z "$c" ] && c=$(ls log/sock_v4/off_nogeom_noattn_intent/*/policy_last.ckpt | tail -1)
echo "ckpt $c"; [ -f "$(dirname $c)/modality_split.json" ] && { echo "unexpected modality_split.json"; exit 1; }
g() { flock $LOCK env OMP_NUM_THREADS=3 "$@" systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 $PY -W ignore; }
for t in hold vary; do flock $LOCK env TOUCH=$t OMP_NUM_THREADS=3 systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 $PY -W ignore analysis/modality_gate/agg_compare.py $c m14_mix M14 mix; done
flock $LOCK env OMP_NUM_THREADS=3 systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 $PY -W ignore analysis/modality_gate/agg_compare.py $c m14_mix T mix
flock $LOCK env OMP_NUM_THREADS=3 systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 $PY -W ignore analysis/modality_gate/arm_motion.py m14=$c
(cd analysis/modality_gate && CKPT=$(realpath ../../$c) SKIP=2 OMP_NUM_THREADS=3 CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 nice -n 15 $PY -W ignore stall_m14.py m14 1 ens raw)
date; touch analysis/modality_gate/out/m14_secondary.done
