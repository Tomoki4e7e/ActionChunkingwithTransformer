#!/usr/bin/env bash
# D-2 attention guidance on top of A+B: continue the A+B 10k model for 3000 epochs (about 40 min).
#   nohup ./train_sock_v4_d2.sh > log/sock_v4/p2_d2.log 2>&1 &
# Override with environment variables, e.g. ATTN_WEIGHT=0.1 EPOCHS=5000 ./train_sock_v4_d2.sh
set -euo pipefail
cd "$(dirname -- "$0")"

python_bin=/home/airec/anaconda3/envs/env_inoue/bin/python
weight=${ATTN_WEIGHT:-0.05}
epochs=${EPOCHS:-3000}
init=${INIT_CKPT:-log/sock_v4/rgb_aug_maskaug_tactile_token/20261210_0041_02/policy_last.ckpt}

if pgrep -f "src/imitate_episodes.py" > /dev/null; then
    echo "Another imitate_episodes.py is running; stop it first." >&2
    exit 1
fi

args=(
    --dataset_dir ./dataset/prepro_data/sock_regrasping_dataset_v4_rgb
    --ckpt_dir ./log/sock_v4/rgb_aug_maskaug_d2_tactile_token
    --policy_class ACT --image_mode rgb --state_dim 216 --separate_tactile_token
    --rgb_aug --mask_aug --attn_guide_weight "$weight"
    --chunk_size 50 --batch_size 8 --lr 3e-5 --kl_weight 10
    --num_epochs "$epochs" --seed 0 --device 0 --num_workers 4
    --start_metric_splits test eval --wandb
    --init_ckpt "$init"
)
echo "$(date '+%F %T') start D-2 (weight $weight, $epochs epochs, init $init)"
WANDB_NAME=${WANDB_NAME:-v4_p2_maskaug_d2} MPLBACKEND=Agg exec "$python_bin" src/imitate_episodes.py "${args[@]}"
