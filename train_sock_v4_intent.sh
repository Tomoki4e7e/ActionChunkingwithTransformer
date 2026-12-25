#!/usr/bin/env bash
# Model ⑭ (analysis/modality_gate/README, "⑭", base changed to ④ at 17:10): ④ (plain ACT, same settings / seed / epochs) + gripper intent targets (src/intent_target_act.py).
# WAIT_PID: wait for that process (⑫b's training) to end before starting. Only epoch 16000, last and best are saved.
# Then, one evaluation at a time: agg_compare M14 (touch hold / vary) and T, eval_act demos / reach, reopen_timing openloop; ④ + ref as reference.
set -euo pipefail
cd "$(dirname -- "$0")"
name=${NAME:-m14_intent}; ckpt=${CKPT_DIR:-log/sock_v4/off_nogeom_noattn_intent}
py=/home/airec/anaconda3/envs/env_inoue/bin/python; out=analysis/progress_act/out
if [[ -n ${WAIT_PID:-} ]]; then while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done; fi
until (( $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) >= 10 )); do sleep 30; done
avail=$(df --output=avail -BG . | tail -1 | tr -dc 0-9); (( avail >= 10 )) || { echo "only ${avail} GB free" >&2; exit 1; }
export SCRIPT=src/intent_target_act.py MODALITY_SPLIT=none
echo "$(date '+%F %T') ⑭ training start"
ALLOW_PARALLEL=1 GEOM=0 ATTN=0 TOKENS=none TACTILE_DROP=0 EPOCHS=${EPOCHS:-16001} CKPT_DIR=$ckpt ./train_sock_v4_progress_tokens.sh
c=$(ls -t "$ckpt"/*/policy_epoch_${KEEP_EPOCH:-16000}_seed_0.ckpt 2>/dev/null | head -1 || true); [[ -n $c ]] || c=$(ls -t "$ckpt"/*/policy_last.ckpt | head -1)
m4=log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt
[[ ! -e $(dirname "$c")/modality_split.json ]] || { echo "⑭ checkpoint has modality_split.json" >&2; exit 1; }
exec 9> $out/.eval.lock; flock 9
until (( $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) >= 8 )); do sleep 20; done
run() { OMP_NUM_THREADS=3 systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 $py -W ignore "$@" 2>&1 | grep -v "param\|KL\|^selfclose [0-9]\|^rollout [0-9]"; }
{
  for t in hold vary; do
    TOUCH=$t run analysis/modality_gate/agg_compare.py "$c" $name M14 raw,plain
    TOUCH=$t run analysis/modality_gate/agg_compare.py "$m4" m4 M14 raw,ref
  done
  run analysis/modality_gate/agg_compare.py "$c" $name T raw,plain,ref
  run analysis/modality_gate/reopen_timing.py openloop "m4=$m4" "$name=$c"
  for m in demos reach; do echo "== $m"; run analysis/modality_gate/eval_act.py $m "$c" $name; done
} > $out/$name.txt 2>&1
date > $out/$name.done
