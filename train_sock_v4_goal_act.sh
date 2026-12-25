#!/usr/bin/env bash
# Model ⑪: ④'s settings (no geometry aux loss, no attention guidance, no tokens, no tactile dropout; same seed, epochs, augmentations)
# + the arm plan conditioned on the predicted next-contact goal (src/goal_act.py). GOAL_HEADS = goal_heads.pt of analysis/next_contact/goal_heads.py.
# Only epoch 16000, last and best are saved. Then, one evaluation at a time (analysis/next_contact/eval_goal_act.py):
#   ⑪ rollout (plain + RETURN, torque-corrected), demos, reach, regrasp, goal swap;  ④ rollout (plain + RETURN)
set -euo pipefail
cd "$(dirname -- "$0")"
: "${GOAL_HEADS:?}"
name=m11_goal_act; ckpt=${CKPT_DIR:-log/sock_v4/off_nogeom_noattn_goalact}
export SCRIPT=src/goal_act.py GOAL_HEADS
ALLOW_PARALLEL=1 GEOM=0 ATTN=0 TOKENS=none TACTILE_DROP=0 EPOCHS=${EPOCHS:-16001} CKPT_DIR=$ckpt ./train_sock_v4_progress_tokens.sh
[[ ${SMOKE:-0} == 1 ]] && exit 0
out=analysis/progress_act/out; py=/home/airec/anaconda3/envs/env_inoue/bin/python
c=$(ls -t "$ckpt"/*/policy_epoch_16000_seed_0.ckpt | head -1)
c4=log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt
exec 9> $out/.eval.lock; flock 9
until (( $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) >= 8 )); do sleep 20; done
run() { echo "== $*"; OMP_NUM_THREADS=3 systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 $py -W ignore analysis/next_contact/eval_goal_act.py "$@" 2>&1 | grep -v "param\|KL"; }
{ for m in rollout demos reach regrasp swap; do run $m "$c" $name; done; run rollout "$c4" m4_nogeom_noattn; } > $out/$name.txt 2>&1
date > $out/$name.done
