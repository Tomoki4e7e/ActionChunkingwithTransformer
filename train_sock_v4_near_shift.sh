#!/usr/bin/env bash
# Model ⑮ (analysis/reaim_design/v2/README.md, stage 3b): ④ with the near-closing scene shift as the only change. Saves epoch 16000, last, best.
# Keeps running when a robot trial (rt_control) starts (owner, 2026-12-24).
set -euo pipefail
cd "$(dirname -- "$0")"
avail=$(df --output=avail -BG . | tail -1 | tr -dc 0-9); (( avail >= 7 )) || { echo "only ${avail} GB free" >&2; exit 1; }
export SCRIPT=src/near_shift_act.py ALLOW_PARALLEL=1 GEOM=0 ATTN=0 TOKENS=none TACTILE_DROP=0 EPOCHS=${EPOCHS:-16001}
export CKPT_DIR=${CKPT_DIR:-log/sock_v4/off_nogeom_noattn_nearshift}
setsid ./train_sock_v4_progress_tokens.sh & pid=$!
trap 'kill -- -$pid 2>/dev/null' TERM INT
while kill -0 $pid 2>/dev/null; do
    sleep 5
done
wait $pid
