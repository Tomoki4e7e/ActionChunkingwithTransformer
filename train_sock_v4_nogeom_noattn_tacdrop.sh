#!/usr/bin/env bash
# ⑥: ④ (no geometry aux loss, no attention guidance) + tactile dropout 0.3 only, NO tokens. Everything else as ④.
# Separates the effect of tactile dropout from the tokens of ⑤. Runs the offline evaluation right after training -> analysis/progress_act/out/m6_nogeom_noattn_tacdrop.txt
set -euo pipefail
cd "$(dirname -- "$0")"
ckpt=${CKPT_DIR:-log/sock_v4/off_nogeom_noattn_tacdrop03}
GEOM=0 ATTN=0 TOKENS=none TACTILE_DROP=0.3 EPOCHS=${EPOCHS:-16001} CKPT_DIR=$ckpt ./train_sock_v4_progress_tokens.sh
[[ ${SMOKE:-0} == 1 ]] && exit 0
out=analysis/progress_act/out
until (( $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) >= 8 )); do sleep 20; done
analysis/progress_act/run_eval.sh "$(ls -t "$ckpt"/*/policy_epoch_16000_seed_0.ckpt | head -1)" m6_nogeom_noattn_tacdrop > $out/m6_nogeom_noattn_tacdrop.txt 2>&1
date > $out/m6_nogeom_noattn_tacdrop.done
