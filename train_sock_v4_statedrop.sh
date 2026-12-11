#!/usr/bin/env bash
# State-input dropout (docs/rgb_aug_progress.md §8-2): continue the full-augmentation + D-2 model
# (15k) with the decoder state tokens dropped per sample, then run gating_eval on test and eval.
#   nohup ./train_sock_v4_statedrop.sh > log/sock_v4/statedrop_p03.log 2>&1 &
# Environment variables (defaults in brackets):
#   PROPRIO_DROP [0.3]  joint-angle + torque token      TACTILE_DROP [0]  tactile token
#   ATTN_WEIGHT [0.05]  D-2 weight (0 = off)            EPOCHS [5000]
#   INIT_CKPT [full aug + D-2, 15k]; INIT_CKPT=none trains from scratch (use EPOCHS=20000)
#   CKPT_DIR / WANDB_NAME   ALLOW_PARALLEL=1 for side-by-side runs
set -euo pipefail
cd "$(dirname -- "$0")"

python_bin=/home/airec/anaconda3/envs/env_inoue/bin/python
proprio=${PROPRIO_DROP:-0.3}
tactile=${TACTILE_DROP:-0}
weight=${ATTN_WEIGHT:-0.05}
epochs=${EPOCHS:-5000}
init=${INIT_CKPT:-log/sock_v4/rgb_full_aug_d2_tactile_token/20261210_1345_30/policy_last.ckpt}
tag="p${proprio/./}_t${tactile/./}"
d2=log/sock_v4/rgb_full_aug_d2_tactile_token/20261210_1345_30/policy_last.ckpt
if [[ $init == none ]]; then
    tag="scratch_${tag}"
    init_args=()
    refs=("$d2" log/sock_v4/rgb_full_aug_d2_statedrop_p03_t0/20261211_0200_04/policy_last.ckpt)
else
    init_args=(--init_ckpt "$init")
    refs=("$init")
fi
ckpt_dir=${CKPT_DIR:-./log/sock_v4/rgb_full_aug_d2_statedrop_${tag}}

if [[ ${ALLOW_PARALLEL:-0} != 1 ]] && pgrep -f "src/imitate_episodes.py" > /dev/null; then
    echo "Another imitate_episodes.py is running; stop it first (or set ALLOW_PARALLEL=1)." >&2
    exit 1
fi

args=(
    --dataset_dir ./dataset/prepro_data/sock_regrasping_dataset_v4_rgb
    --ckpt_dir "$ckpt_dir"
    --policy_class ACT --image_mode rgb --state_dim 216 --separate_tactile_token
    --rgb_aug --shadow_aug --mask_aug --occlusion_aug --attn_guide_weight "$weight"
    --proprio_dropout "$proprio" --tactile_dropout "$tactile"
    --chunk_size 50 --batch_size 8 --lr 3e-5 --kl_weight 10
    --num_epochs "$epochs" --seed 0 --device 0 --num_workers 4
    --start_metric_splits test eval --wandb
    "${init_args[@]}"
)
echo "$(date '+%F %T') start state dropout (proprio $proprio, tactile $tactile, D-2 $weight, $epochs epochs, init $init)"
WANDB_NAME=${WANDB_NAME:-v4_full_d2_statedrop_${tag}} MPLBACKEND=Agg "$python_bin" src/imitate_episodes.py "${args[@]}"

# Newest run directory of this ckpt_dir, compared with the no-augmentation model and its init
# (from scratch: with D2 and the proprio-0.3 continuation).
run_dir=$(ls -td "$ckpt_dir"/*/ | head -1)
new_ckpt="${run_dir%/}/policy_last.ckpt"
for split in test eval; do
    echo "$(date '+%F %T') gating_eval $split"
    "$python_bin" src/gating_eval.py \
        --ckpt log/sock_v4/rgb_tactile_token/20261209_1830_13/policy_last.ckpt "${refs[@]}" "$new_ckpt" \
        --dataset_dir dataset/prepro_data/sock_regrasping_dataset_v4_rgb --split "$split" \
        --out "output/gating_eval/statedrop_${tag}_${split}"
done
echo "$(date '+%F %T') done: $new_ckpt, output/gating_eval/statedrop_${tag}_{test,eval}/summary.csv"
