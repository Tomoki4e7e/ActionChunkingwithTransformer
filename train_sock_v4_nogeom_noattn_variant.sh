#!/usr/bin/env bash
# ④ (no geometry aux loss, no attention guidance, no tokens) + one tactile-dropout variant, then the offline evaluation (one evaluation at a time).
#   VARIANT=hand  ⑦: per-hand tactile dropout 0.3 (src/train_hand_tactile_dropout.py), no whole-token tactile dropout
#   VARIANT=tac01 ⑧: whole-token tactile dropout 0.1 (both hands together, as ⑥ with 0.3)
set -euo pipefail
cd "$(dirname -- "$0")"
case ${VARIANT:?} in
    hand)  name=m7_nogeom_noattn_handdrop03; ckpt=log/sock_v4/off_nogeom_noattn_handdrop03; td=0; export SCRIPT=src/train_hand_tactile_dropout.py HAND_TACTILE_DROP=0.3 ;;
    tac01) name=m8_nogeom_noattn_tacdrop01;  ckpt=log/sock_v4/off_nogeom_noattn_tacdrop01;  td=0.1 ;;
    *) echo "unknown VARIANT $VARIANT" >&2; exit 1 ;;
esac
ckpt=${CKPT_DIR:-$ckpt}
ALLOW_PARALLEL=1 GEOM=0 ATTN=0 TOKENS=none TACTILE_DROP=$td EPOCHS=${EPOCHS:-16001} CKPT_DIR=$ckpt ./train_sock_v4_progress_tokens.sh
[[ ${SMOKE:-0} == 1 ]] && exit 0
out=analysis/progress_act/out
exec 9> $out/.eval.lock; flock 9
until (( $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) >= 8 )); do sleep 20; done
analysis/progress_act/run_eval.sh "$(ls -t "$ckpt"/*/policy_epoch_16000_seed_0.ckpt | head -1)" $name > $out/$name.txt 2>&1
date > $out/$name.done
