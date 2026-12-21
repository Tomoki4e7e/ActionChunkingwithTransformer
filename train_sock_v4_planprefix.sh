#!/usr/bin/env bash
# Plan prefix (src/detr/models/detr_vae.py, src/policy.py): the OFF model (tactile offset augmentation only, empty-close
# pattern removed for both grippers; docs/real_robot_tacoffset.md) trained from scratch with the same settings and seed,
# plus the first steps of the plan in execution as input tokens.
#   nohup ./train_sock_v4_planprefix.sh > log/sock_v4/planprefix.log 2>&1 &
# Environment variables (defaults in brackets):
#   PREFIX_LEN [15]   steps of the plan given at most     PREFIX_DROP [0.3]  share of samples without a plan
#   EPOCHS [20000]    CKPT_DIR    WANDB_NAME    ALLOW_PARALLEL=1 for side-by-side runs
#   WANDB_MODE [offline]  the history stays in the run folder (send it later with `wandb sync`); online = as the other scripts
set -euo pipefail
cd "$(dirname -- "$0")"

python_bin=/home/airec/anaconda3/envs/env_inoue/bin/python
len=${PREFIX_LEN:-15}
drop=${PREFIX_DROP:-0.3}
epochs=${EPOCHS:-20000}
tag="len${len}_drop${drop/./}"
ckpt_dir=${CKPT_DIR:-./log/sock_v4/rgb_full_aug_d2_geom_w10_backbone_p03_camgeom_tacaug_sceneshift_empty_both_offset_planprefix_${tag}}

if [[ ${ALLOW_PARALLEL:-0} != 1 ]] && pgrep -f "src/imitate_episodes.py" > /dev/null; then
    echo "Another imitate_episodes.py is running; stop it first (or set ALLOW_PARALLEL=1)." >&2
    exit 1
fi

args=(
    --dataset_dir ./dataset/prepro_data/sock_regrasping_dataset_v4_rgb
    --ckpt_dir "$ckpt_dir"
    --policy_class ACT --image_mode rgb --state_dim 216 --separate_tactile_token
    --rgb_aug --shadow_aug --mask_aug --occlusion_aug --attn_guide_weight 0.05
    --proprio_dropout 0.3 --tactile_dropout 0
    --geom_aux_weight 1.0 --geom_aux_source backbone
    --chunk_size 50 --batch_size 8 --lr 3e-5 --kl_weight 10
    --num_epochs "$epochs" --seed 0 --device 0 --num_workers 4
    --start_metric_splits test eval --wandb
    --rgb_aug_geometry shift_x=4.9,shift_up=3.3,shift_down=3.3,rotate_deg=1.15,scale=0.979:1.021,anchor=0.5:0.5
    --tactile_aug p=0.8,gain=1:1,taxel_sd=0,offset_scale=1.5
    --scene_shift default
    --tactile_empty_pattern log/tactile_empty_pattern/both.npz
    --plan_prefix_len "$len" --plan_prefix_drop "$drop"
)
echo "$(date '+%F %T') start plan prefix (at most $len steps, $drop without a plan, $epochs epochs)"
WANDB_MODE=${WANDB_MODE:-offline} WANDB_NAME=${WANDB_NAME:-v4_off_planprefix_${tag}} MPLBACKEND=Agg OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    "$python_bin" src/imitate_episodes.py "${args[@]}"
echo "$(date '+%F %T') done: $(ls -td "$ckpt_dir"/*/ | head -1)"
