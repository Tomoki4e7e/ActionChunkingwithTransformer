#!/usr/bin/env bash
# 1. OFF16K settings without the geometry auxiliary loss (no tokens, no tactile dropout, as OFF16K)
# 2. when it is done: image features, stages, progress and touch prediction again from THAT policy (no geometry anywhere), then the policy with the two tokens, also without
#    the geometry loss; the other settings as off_surprise_progress_drop03_tacdrop03
set -euo pipefail
cd "$(dirname -- "$0")"
export ALLOW_PARALLEL=1 GEOM=0 EPOCHS=${EPOCHS:-16001} OMP_NUM_THREADS=4
base=${BASE_DIR:-log/sock_v4/off_nogeom}; with=${TOKEN_DIR:-log/sock_v4/off_nogeom_surprise_progress_drop03_tacdrop03}; tokens=${TOKENS_OUT:-log/progress_tokens/nogeom}; feat=${FEAT:-feat_nogeom}
python=/home/airec/anaconda3/envs/env_inoue/bin/python
TOKENS=none TACTILE_DROP=0 CKPT_DIR=$base ./train_sock_v4_progress_tokens.sh
ckpt=$(realpath "$(ls -t "$base"/*/policy_epoch_$((EPOCHS - 1))_seed_0.ckpt | head -1)")
for _ in 1 2 3 4 5; do out=$("$python" -W ignore src/progress_tokens.py extract "$feat" "$ckpt"); echo "$out"; grep -q '^complete' <<< "$out" && break; done
"$python" -W ignore src/progress_tokens.py fit "$tokens" "$feat" "$ckpt"
TOKENS=$tokens CKPT_DIR=$with ./train_sock_v4_progress_tokens.sh
