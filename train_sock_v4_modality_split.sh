#!/usr/bin/env bash
# Model ⑬ (reference of analysis/modality_gate): ④'s settings (no geometry aux loss, no attention guidance, no tokens, no tactile
# dropout; same seed, epochs, augmentations) + the fixed hand split of src/modality_split_act.py (arm outputs never see the touch).
# Only epoch 16000, last and best are saved. Then, one evaluation at a time (analysis/modality_gate/eval_act.py):
#   rollout (plain + return, torque-corrected), demos, reach, regrasp
set -euo pipefail
cd "$(dirname -- "$0")"
split=${MODALITY_SPLIT:-hand}; name=${NAME:-m13_hand_split}; ckpt=${CKPT_DIR:-log/sock_v4/off_nogeom_noattn_handsplit}
export SCRIPT=src/modality_split_act.py MODALITY_SPLIT=$split
ALLOW_PARALLEL=1 GEOM=0 ATTN=0 TOKENS=none TACTILE_DROP=0 EPOCHS=${EPOCHS:-16001} CKPT_DIR=$ckpt ./train_sock_v4_progress_tokens.sh
[[ ${SMOKE:-0} == 1 ]] && exit 0
out=analysis/progress_act/out; py=/home/airec/anaconda3/envs/env_inoue/bin/python
c=$(ls -t "$ckpt"/*/policy_epoch_16000_seed_0.ckpt | head -1)
exec 9> $out/.eval.lock; flock 9
until (( $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) >= 8 )); do sleep 20; done
run() { echo "== $*"; OMP_NUM_THREADS=3 systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 $py -W ignore analysis/modality_gate/eval_act.py "$@" 2>&1 | grep -v "param\|KL"; }
{ for m in rollout demos reach regrasp; do run $m "$c" $name; done; } > $out/$name.txt 2>&1
date > $out/$name.done
