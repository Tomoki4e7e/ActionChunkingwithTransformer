#!/usr/bin/env bash
# Model ⑫b (analysis/modality_gate README, ⑫b section): ④'s settings (no geometry aux loss, no attention guidance, no tokens, no tactile
# dropout; same seed, epochs, augmentations) + learned modality weighting of the arm outputs (src/modality_weight_act.py); grippers on ④'s path.
# Only epoch 16000, last and best are saved. Then, one evaluation at a time (analysis/modality_gate/eval_act.py):
#   rollout (plain + return, torque-corrected), demos, reach, regrasp
set -euo pipefail
cd "$(dirname -- "$0")"
name=${NAME:-m12b_arm_weight}; ckpt=${CKPT_DIR:-log/sock_v4/off_nogeom_noattn_armweight}
export SCRIPT=src/modality_weight_act.py
ALLOW_PARALLEL=1 GEOM=0 ATTN=0 TOKENS=none TACTILE_DROP=0 EPOCHS=${EPOCHS:-16001} CKPT_DIR=$ckpt ./train_sock_v4_progress_tokens.sh
[[ ${SMOKE:-0} == 1 ]] && exit 0
out=analysis/progress_act/out; py=/home/airec/anaconda3/envs/env_inoue/bin/python
c=$(ls -t "$ckpt"/*/policy_epoch_16000_seed_0.ckpt | head -1)
exec 9> $out/.eval.lock; flock 9
until (( $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) >= 8 )); do sleep 20; done
run() { echo "== $*"; OMP_NUM_THREADS=3 systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 $py -W ignore analysis/modality_gate/eval_act.py "$@" 2>&1 | grep -v "param\|KL"; }
{ for m in rollout demos reach regrasp; do run $m "$c" $name; done; } > $out/$name.txt 2>&1
OMP_NUM_THREADS=3 systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 $py -W ignore analysis/modality_gate/eval_mw.py "$c" >> $out/$name.txt 2>&1
date > $out/$name.done
