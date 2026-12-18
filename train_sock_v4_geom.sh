#!/usr/bin/env bash
# Auxiliary garment-geometry loss (docs/rgb_aug_progress.md §3, §7.9): the scratch state-dropout recipe
# (full augmentation + D-2 + proprio dropout 0.3) plus a head that predicts the sock centroid, the opening
# and the gripper -> opening offsets from the image tokens. Then gating_eval (per position) and the
# position gain (position_readout_eval) against the no-augmentation model and the scratch state-dropout model.
#   nohup ./train_sock_v4_geom.sh > log/sock_v4/geom_w1_backbone.log 2>&1 &
# Environment variables (defaults in brackets):
#   GEOM_WEIGHT [1.0]   auxiliary loss weight            GEOM_SOURCE [backbone]  backbone | memory
#   PROPRIO_DROP [0.3]  ATTN_WEIGHT [0.05]  EPOCHS [20000]  INIT_CKPT [none = from scratch]
#   RGB_GEOM [none]     --rgb_aug_geometry ranges (measure with src/camera_alignment.py, docs §7.11); adds _camgeom to the tag
#   TACTILE_AUG [none]  --tactile_aug ("default" = measured ranges, or "p=..,gain=a:b,taxel_sd=..,offset_scale=.."; size with
#                       src/tactile_alignment.py, docs §7.12); adds _tacaug to the tag and runs src/regrasp_reach_eval.py
#   SCENE_SHIFT [none]  --scene_shift ("default" = fitted ranges, or "p=..,dx=..,dy=..,min_lead=.."; needs
#                       <dataset>/scene_shift_fit.npz from src/scene_shift_fit.py, docs §7.13); adds _sceneshift to the
#                       tag and runs src/regrasp_reach_eval.py on the real tacaug runs with --grasp_offset
#   RESIDUAL [none]     --residual_tactile: folder of src/pretrain_residual_tactile.py (docs/residual_tactile_encoder_design.md);
#                       adds _<folder name> to the tag
#   TACTILE_AUG_RIGHT [none]  --tactile_aug_right: other --tactile_aug settings for the right gripper, e.g.
#                       "gain=1:1,taxel_sd=0,offset_scale=1.5" (baseline offset only); adds _tacR to the tag
#   EMPTY_PATTERN [none]  --tactile_empty_pattern: right empty-close pattern removal (src/tactile_empty_pattern.py fit
#                       output, e.g. log/tactile_empty_pattern/right.npz); adds _empty to the tag
#   TAG_EXTRA [none]    adds _<value> to the tag (and to the folders of checkpoints and results): runs that differ only in values
#   SKIP_EVAL=1         stop after training (smoke tests)
#   CKPT_DIR / WANDB_NAME   ALLOW_PARALLEL=1 for side-by-side runs
set -euo pipefail
cd "$(dirname -- "$0")"

python_bin=/home/airec/anaconda3/envs/env_inoue/bin/python
geom=${GEOM_WEIGHT:-1.0}
source=${GEOM_SOURCE:-backbone}
proprio=${PROPRIO_DROP:-0.3}
weight=${ATTN_WEIGHT:-0.05}
epochs=${EPOCHS:-20000}
init=${INIT_CKPT:-none}
rgb_geom=${RGB_GEOM:-none}
tactile_aug=${TACTILE_AUG:-none}
scene_shift=${SCENE_SHIFT:-none}
residual=${RESIDUAL:-none}
tactile_aug_right=${TACTILE_AUG_RIGHT:-none}
empty_pattern=${EMPTY_PATTERN:-none}
tag="w${geom/./}_${source}_p${proprio/./}"
[[ $rgb_geom != none ]] && tag="${tag}_camgeom"
[[ $tactile_aug != none ]] && tag="${tag}_tacaug"
[[ $scene_shift != none ]] && tag="${tag}_sceneshift"
[[ $residual != none ]] && tag="${tag}_$(basename "$residual")"
[[ $tactile_aug_right != none ]] && tag="${tag}_tacR"
[[ $empty_pattern != none ]] && tag="${tag}_empty"
[[ ${TAG_EXTRA:-none} != none ]] && tag="${tag}_${TAG_EXTRA}"
ckpt_dir=${CKPT_DIR:-./log/sock_v4/rgb_full_aug_d2_geom_${tag}}

if [[ ${ALLOW_PARALLEL:-0} != 1 ]] && pgrep -f "src/imitate_episodes.py" > /dev/null; then
    echo "Another imitate_episodes.py is running; stop it first (or set ALLOW_PARALLEL=1)." >&2
    exit 1
fi
init_args=()
[[ $init != none ]] && init_args=(--init_ckpt "$init")
geom_args=()
[[ $rgb_geom != none ]] && geom_args=(--rgb_aug_geometry "$rgb_geom")
[[ $tactile_aug != none ]] && geom_args+=(--tactile_aug "$tactile_aug")
[[ $scene_shift != none ]] && geom_args+=(--scene_shift "$scene_shift")
[[ $residual != none ]] && geom_args+=(--residual_tactile "$residual")
[[ $tactile_aug_right != none ]] && geom_args+=(--tactile_aug_right "$tactile_aug_right")
[[ $empty_pattern != none ]] && geom_args+=(--tactile_empty_pattern "$empty_pattern")

args=(
    --dataset_dir ./dataset/prepro_data/sock_regrasping_dataset_v4_rgb
    --ckpt_dir "$ckpt_dir"
    --policy_class ACT --image_mode rgb --state_dim 216 --separate_tactile_token
    --rgb_aug --shadow_aug --mask_aug --occlusion_aug --attn_guide_weight "$weight"
    --proprio_dropout "$proprio" --tactile_dropout 0
    --geom_aux_weight "$geom" --geom_aux_source "$source"
    --chunk_size 50 --batch_size 8 --lr 3e-5 --kl_weight 10
    --num_epochs "$epochs" --seed 0 --device 0 --num_workers 4
    --start_metric_splits test eval --wandb
    "${init_args[@]}" "${geom_args[@]}"
)
echo "$(date '+%F %T') start geometry aux (weight $geom, source $source, proprio $proprio, D-2 $weight, $epochs epochs, init $init, rgb geometry $rgb_geom, tactile aug $tactile_aug, scene shift $scene_shift, residual tactile $residual, right tactile aug $tactile_aug_right, empty pattern $empty_pattern)"
WANDB_NAME=${WANDB_NAME:-v4_full_d2_geom_${tag}} MPLBACKEND=Agg "$python_bin" src/imitate_episodes.py "${args[@]}"

run_dir=$(ls -td "$ckpt_dir"/*/ | head -1)
run_dir=${run_dir%/}
[[ ${SKIP_EVAL:-0} == 1 ]] && { echo "$(date '+%F %T') done (SKIP_EVAL=1): $run_dir"; exit 0; }
none=log/sock_v4/rgb_tactile_token/20261209_1830_13/policy_last.ckpt
scr=log/sock_v4/rgb_full_aug_d2_statedrop_scratch_p03_t0/20261211_0849_22/policy_epoch_16000_seed_0.ckpt
refs=("$none" "$scr")
geom_ref=log/sock_v4/rgb_full_aug_d2_geom_w10_backbone_p03/20261211_1619_23/policy_last.ckpt
[[ -f $geom_ref && $run_dir != */rgb_full_aug_d2_geom_w10_backbone_p03/* ]] && refs+=("$geom_ref")
cam_ref=log/sock_v4/rgb_full_aug_d2_geom_w10_backbone_p03_camgeom/20261212_0057_13/policy_epoch_16000_seed_0.ckpt
[[ -f $cam_ref && $run_dir != */rgb_full_aug_d2_geom_w10_backbone_p03_camgeom/* ]] && refs+=("$cam_ref")
ss_ref=log/sock_v4/rgb_full_aug_d2_geom_w10_backbone_p03_camgeom_tacaug_sceneshift/20261214_1751_06/policy_epoch_16000_seed_0.ckpt
[[ ($residual != none || $tactile_aug_right != none || $empty_pattern != none) && -f $ss_ref ]] && refs+=("$ss_ref")   # same recipe otherwise
candidates=("$run_dir/policy_last.ckpt")
for e in 12000 16000; do
    [[ -f "$run_dir/policy_epoch_${e}_seed_0.ckpt" ]] && candidates+=("$run_dir/policy_epoch_${e}_seed_0.ckpt")
done
out=output/geom_aux/${tag}
for split in test eval train; do
    echo "$(date '+%F %T') gating_eval $split"
    "$python_bin" src/gating_eval.py --ckpt "${refs[@]}" "${candidates[@]}" \
        --dataset_dir dataset/prepro_data/sock_regrasping_dataset_v4_rgb --split "$split" --out "$out/gating_$split"
done
"$python_bin" src/gating_by_position.py "$out"/gating_{test,eval,train}/per_frame.csv \
    --bins near:5,7.5 far:10,12.5,15 --pool_splits --out "$out/gating_near_far.csv"
echo "$(date '+%F %T') position_readout_eval"
"$python_bin" src/position_readout_eval.py --ckpt "${refs[@]}" "${candidates[@]}" \
    --splits test eval train --out "$out/position_readout"
if [[ $tactile_aug != none ]]; then
    echo "$(date '+%F %T') regrasp_reach_eval"
    "$python_bin" src/regrasp_reach_eval.py --ckpt "${refs[@]}" "${candidates[@]}" --splits test train \
        --out "$out/regrasp_reach"
fi
if [[ $scene_shift != none ]]; then
    # Planned right grasp height vs the opening, on the real inputs of the 12-14 tacaug runs (docs §7.13).
    tac=log/sock_v4/rgb_full_aug_d2_geom_w10_backbone_p03_camgeom_tacaug/20261213_1837_30
    echo "$(date '+%F %T') regrasp_reach_eval --grasp_offset"
    "$python_bin" src/regrasp_reach_eval.py --ckpt "$cam_ref" "$tac/policy_last.ckpt" "$tac/policy_epoch_12000_seed_0.ckpt" \
        "${candidates[@]}" --real 'output/online/eval_tac*_normal_*cm_*' --splits test \
        --grasp_offset ./dataset/prepro_data/sock_regrasping_dataset_v4_rgb/scene_shift_fit.npz --out "$out/grasp_offset"
fi
echo "$(date '+%F %T') done: $run_dir, results in $out"
