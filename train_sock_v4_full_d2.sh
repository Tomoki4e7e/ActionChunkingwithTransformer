#!/usr/bin/env bash
# Policy 2: continue the full-augmentation model (A+B+C-1+C-2, 10k) with D-2 for 5000 epochs (about 1 h).
#   nohup ./train_sock_v4_full_d2.sh > log/sock_v4/full_d2_cont.log 2>&1 &
# Override with environment variables, e.g. ATTN_WEIGHT=0 ./train_sock_v4_full_d2.sh (no D-2)
# Both side by side: see docs/rgb_aug_progress.md or use ALLOW_PARALLEL=1 with separate CKPT_DIR/WANDB_NAME.
set -euo pipefail
cd "$(dirname -- "$0")"

python_bin=/home/airec/anaconda3/envs/env_inoue/bin/python
weight=${ATTN_WEIGHT:-0.05}
epochs=${EPOCHS:-5000}
init=${INIT_CKPT:-log/sock_v4/rgb_full_aug_tactile_token/20261210_0040_42/policy_last.ckpt}

# ALLOW_PARALLEL=1 skips this check (e.g. to run the D-2 and no-D-2 continuations side by side).
if [[ ${ALLOW_PARALLEL:-0} != 1 ]] && pgrep -f "src/imitate_episodes.py" > /dev/null; then
    echo "Another imitate_episodes.py is running; stop it first (or set ALLOW_PARALLEL=1)." >&2
    exit 1
fi

args=(
    --dataset_dir ./dataset/prepro_data/sock_regrasping_dataset_v4_rgb
    --ckpt_dir "${CKPT_DIR:-./log/sock_v4/rgb_full_aug_d2_tactile_token}"
    --policy_class ACT --image_mode rgb --state_dim 216 --separate_tactile_token
    --rgb_aug --shadow_aug --mask_aug --occlusion_aug --attn_guide_weight "$weight"
    --chunk_size 50 --batch_size 8 --lr 3e-5 --kl_weight 10
    --num_epochs "$epochs" --seed 0 --device 0 --num_workers 4
    --start_metric_splits test eval --wandb
    --init_ckpt "$init"
)
echo "$(date '+%F %T') start D-2 (weight $weight, $epochs epochs, init $init)"
WANDB_NAME=${WANDB_NAME:-v4_full_d2_cont} MPLBACKEND=Agg exec "$python_bin" src/imitate_episodes.py "${args[@]}"
