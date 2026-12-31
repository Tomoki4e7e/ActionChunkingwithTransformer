#!/usr/bin/env bash
# ④'s settings and seed (train_sock_v4_progress_tokens.sh GEOM=0 ATTN=0 TOKENS=none TACTILE_DROP=0) + src/arm_touch_act.py:
# the arm outputs get only the touch features of FEATURES (log/arm_touch_features/pc4 or s1), the gripper outputs the full touch.
# Only epoch 16000, last and best are saved.   FEATURES=pc4 ./train_sock_v4_arm_touch.sh
set -euo pipefail
cd "$(dirname -- "$0")"
features=${FEATURES:?pc4 or s1}; epochs=${EPOCHS:-16001}; ckpt_dir=${CKPT_DIR:-./log/sock_v4/off_nogeom_noattn_armtouch_$features}
args=(
    --dataset_dir ./dataset/prepro_data/sock_regrasping_dataset_v4_rgb --ckpt_dir "$ckpt_dir"
    --policy_class ACT --image_mode rgb --state_dim 216 --separate_tactile_token
    --rgb_aug --shadow_aug --mask_aug --occlusion_aug --attn_guide_weight 0
    --proprio_dropout 0.3 --tactile_dropout 0
    --geom_aux_weight 0 --geom_aux_source backbone
    --chunk_size 50 --batch_size 8 --lr 3e-5 --kl_weight 10
    --num_epochs "$epochs" --seed 0 --device 0 --num_workers 4 --start_metric_splits test eval
    --rgb_aug_geometry shift_x=4.9,shift_up=3.3,shift_down=3.3,rotate_deg=1.15,scale=0.979:1.021,anchor=0.5:0.5
    --tactile_aug p=0.8,gain=1:1,taxel_sd=0,offset_scale=1.5 --scene_shift default
    --tactile_empty_pattern log/tactile_empty_pattern/both.npz
    --residual_tactile "log/arm_touch_features/$features"
)
# WANDB=1: record losses and settings with wandb, offline unless WANDB_MODE says otherwise (`wandb sync <run folder>` sends them later)
[[ ${WANDB:-0} == 0 ]] || { args+=(--wandb); export WANDB_PROJECT=${WANDB_PROJECT:-act_sock_v4} WANDB_MODE=${WANDB_MODE:-offline} WANDB_NAME=${WANDB_NAME:-v4_armtouch_$features} WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-v4_armtouch}; }
[[ -z ${INIT_CKPT:-} ]] || args+=(--init_ckpt "$INIT_CKPT")
export MPLBACKEND=Agg OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "$(date '+%F %T') start $features ($epochs epochs)"
/home/airec/anaconda3/envs/env_inoue/bin/python src/arm_touch_act.py "${args[@]}"
echo "$(date '+%F %T') done: $(ls -td "$ckpt_dir"/*/ | head -1)"
