#!/usr/bin/env bash
# Upper-bound experiment: ④ (no geometry aux loss, no attention guidance, no tokens, no tactile dropout) trained on the original
# 100 training demos + one group of the 12 regrasp demos (analysis/regrasp_folds/folds.json), evaluated on the other group.
#   FOLD=A -> ⑨ (train + A, held-out B)    FOLD=B -> ⑩ (train + B, held-out A)
# Then, one evaluation at a time: analysis/progress_act/run_eval.sh, the torque-corrected rollout and diagnostic 3 (regrasp).
set -euo pipefail
cd "$(dirname -- "$0")"
case ${FOLD:?} in A) name=m9_regrasp_trainA ;; B) name=m10_regrasp_trainB ;; *) echo "FOLD must be A or B" >&2; exit 1 ;; esac
ckpt=${CKPT_DIR:-log/sock_v4/off_nogeom_noattn_regrasp$FOLD}
export SCRIPT=src/train_extra_episodes.py EXTRA_EPISODES=analysis/regrasp_folds/folds.json:$FOLD
ALLOW_PARALLEL=1 GEOM=0 ATTN=0 TOKENS=none TACTILE_DROP=0 EPOCHS=${EPOCHS:-16001} CKPT_DIR=$ckpt ./train_sock_v4_progress_tokens.sh
[[ ${SMOKE:-0} == 1 ]] && exit 0
out=analysis/progress_act/out; py=/home/airec/anaconda3/envs/env_inoue/bin/python
exec 9> $out/.eval.lock; flock 9
until (( $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) >= 8 )); do sleep 20; done
c=$(ls -t "$ckpt"/*/policy_epoch_16000_seed_0.ckpt | head -1)
analysis/progress_act/run_eval.sh "$c" $name > $out/$name.txt 2>&1
for m in rollout_torque regrasp; do
    if [[ $m == rollout_torque ]]; then cmd=(analysis/reaim_diagnosis/rollout_torque.py "$c" $name); else cmd=(analysis/reaim_diagnosis/diagnose.py regrasp "$c" $name); fi
    OMP_NUM_THREADS=3 systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 $py -W ignore "${cmd[@]}" 2>&1 | grep -v "param\|KL" >> $out/$name.txt
done
date > $out/$name.done
