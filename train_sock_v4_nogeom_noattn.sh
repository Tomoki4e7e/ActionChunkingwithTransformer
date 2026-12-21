#!/usr/bin/env bash
# OFF16K settings without the geometry auxiliary loss AND without the attention guidance (no tokens, no tactile dropout).
# Waits until the first run (act-surprise-progress) has ended and the second training of train_sock_v4_nogeom.sh has begun, so that never more than two trainings run.
set -euo pipefail
cd "$(dirname -- "$0")"
if [[ ${NOWAIT:-0} != 1 ]]; then
    while systemctl --user is-active -q act-surprise-progress; do sleep 30; done
    while systemctl --user is-active -q act-nogeom && (( $(grep -ac ' start (' log/sock_v4/nogeom.log) < 2 )); do sleep 30; done
    sleep 60
fi
ALLOW_PARALLEL=1 GEOM=0 ATTN=0 TOKENS=none TACTILE_DROP=0 EPOCHS=${EPOCHS:-16001} CKPT_DIR=${CKPT_DIR:-log/sock_v4/off_nogeom_noattn} ./train_sock_v4_progress_tokens.sh
