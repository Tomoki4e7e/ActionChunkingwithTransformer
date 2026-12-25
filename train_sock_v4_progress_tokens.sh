#!/usr/bin/env bash
# OFF16K settings and seed from scratch + tokens of src/progress_tokens.py (touch surprise at every step, learned progress; no garment-specific input).
# Differences to OFF16K: the two tokens, token dropout (PROGRESS_TOKEN_DROP) and tactile dropout (TACTILE_DROP, so that the raw touch token alone cannot carry the contact).
# TOKENS=none: the policy without the tokens (src/imitate_episodes.py as it is)   GEOM=0: without the garment-geometry auxiliary loss
# ATTN=0: without the attention guidance loss
#   nohup ./train_sock_v4_progress_tokens.sh > log/sock_v4/progress_tokens.log 2>&1 &
set -euo pipefail
cd "$(dirname -- "$0")"
tokens=${TOKENS:-log/progress_tokens/v2}
epochs=${EPOCHS:-16001}
ckpt_dir=${CKPT_DIR:-./log/sock_v4/off_surprise_progress_drop03_tacdrop03}
if [[ ${ALLOW_PARALLEL:-0} != 1 ]] && pgrep -f "src/(imitate_episodes|train_progress_tokens).py" > /dev/null; then echo "Another training is running." >&2; exit 1; fi
args=(
    --dataset_dir ./dataset/prepro_data/sock_regrasping_dataset_v4_rgb --ckpt_dir "$ckpt_dir"
    --policy_class ACT --image_mode rgb --state_dim 216 --separate_tactile_token
    --rgb_aug --shadow_aug --mask_aug --occlusion_aug --attn_guide_weight "${ATTN:-0.05}"
    --proprio_dropout 0.3 --tactile_dropout "${TACTILE_DROP:-0.3}"
    --geom_aux_weight "${GEOM:-1.0}" --geom_aux_source backbone
    --chunk_size 50 --batch_size 8 --lr 3e-5 --kl_weight 10
    --num_epochs "$epochs" --seed 0 --device 0 --num_workers 4 --start_metric_splits test eval
    --rgb_aug_geometry shift_x=4.9,shift_up=3.3,shift_down=3.3,rotate_deg=1.15,scale=0.979:1.021,anchor=0.5:0.5
    --tactile_aug p=0.8,gain=1:1,taxel_sd=0,offset_scale=1.5 --scene_shift default
    --tactile_empty_pattern log/tactile_empty_pattern/both.npz
)
script=${SCRIPT:-src/imitate_episodes.py}
if [[ $tokens != none ]]; then script=src/train_progress_tokens.py; args+=(--residual_tactile "$tokens"); fi
export PROGRESS_TOKEN_DROP=${PROGRESS_TOKEN_DROP:-0.3} MPLBACKEND=Agg OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "$(date '+%F %T') start ($epochs epochs)"
/home/airec/anaconda3/envs/env_inoue/bin/python "$script" "${args[@]}"
echo "$(date '+%F %T') done: $(ls -td "$ckpt_dir"/*/ | head -1)"
