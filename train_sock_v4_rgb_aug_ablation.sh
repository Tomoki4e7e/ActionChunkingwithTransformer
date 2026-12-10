#!/usr/bin/env bash
# v4 RGB augmentation ablation: patterns 1+2 run together, then patterns 3+4 (docs/rgb_aug_progress.md).
#   1 full    A+B+C-1+C-2  --rgb_aug --shadow_aug --mask_aug --occlusion_aug
#   2 maskaug A+B          --rgb_aug --mask_aug
#   3 occl    A+C-2        --rgb_aug --occlusion_aug
#   4 shadow  A+C-1        --rgb_aug --shadow_aug
# Each run: 10000 epochs, about 2.3 h alone; two at once share the GPU (expect 3-4 h per batch).
#
#   nohup ./train_sock_v4_rgb_aug_ablation.sh > log/sock_v4/ablation.log 2>&1 &
#   tail -f log/sock_v4/ablation.log            # batch progress; per-run logs: log/sock_v4/p*.log
# Stop everything: kill the script's PID (its runs are stopped with it).
# W&B: export WANDB_API_KEY etc. before starting; add WANDB_MODE=disabled to run without it.
# Start from a later batch: BATCHES="2" ./train_sock_v4_rgb_aug_ablation.sh
set -uo pipefail
cd "$(dirname -- "$0")"

python_bin=/home/airec/anaconda3/envs/env_inoue/bin/python
dataset=./dataset/prepro_data/sock_regrasping_dataset_v4_rgb
log_root=./log/sock_v4
epochs=${EPOCHS:-10000}
workers=${NUM_WORKERS:-4}
batches=${BATCHES:-"1 2"}

declare -A flags=(
    [p1_full]="--rgb_aug --shadow_aug --mask_aug --occlusion_aug"
    [p2_maskaug]="--rgb_aug --mask_aug"
    [p3_occlusion]="--rgb_aug --occlusion_aug"
    [p4_shadow]="--rgb_aug --shadow_aug"
)
declare -A ckpt=(
    [p1_full]=rgb_full_aug_tactile_token
    [p2_maskaug]=rgb_aug_maskaug_tactile_token
    [p3_occlusion]=rgb_aug_occlusion_tactile_token
    [p4_shadow]=rgb_aug_shadow_tactile_token
)
declare -A batch=([1]="p1_full p2_maskaug" [2]="p3_occlusion p4_shadow")

# Refuse to start next to another training: it would silently halve both runs' speed.
if pgrep -f "src/imitate_episodes.py" > /dev/null; then
    echo "Another imitate_episodes.py is running; stop it first:" >&2
    pgrep -af "src/imitate_episodes.py" | head -3 >&2
    exit 1
fi
for name in garment:sock body:foot robot:robot gripper:gripper; do
    [[ -f $dataset/train/camera_right_${name#*:}.packbits.npy ]] || {
        echo "Missing $dataset/train/camera_right_${name#*:}.packbits.npy" >&2; exit 1; }
done

pids=()
trap 'echo "Stopping runs: ${pids[*]:-none}"; kill "${pids[@]}" 2>/dev/null; wait; exit 130' INT TERM

run() {  # name -> starts one training in the background, appends its PID to pids
    local name=$1
    echo "$(date '+%F %T') start $name (${flags[$name]})"
    WANDB_NAME=v4_${name}_seed0 MPLBACKEND=Agg "$python_bin" src/imitate_episodes.py \
        --dataset_dir "$dataset" \
        --ckpt_dir "$log_root/${ckpt[$name]}" \
        --policy_class ACT --image_mode rgb --state_dim 216 --separate_tactile_token \
        ${flags[$name]} \
        --chunk_size 50 --batch_size 8 --lr 3e-5 --kl_weight 10 \
        --num_epochs "$epochs" --seed 0 --device 0 --num_workers "$workers" \
        --start_metric_splits test eval --wandb \
        > "$log_root/$name.log" 2>&1 &
    pids+=($!)
}

failed=()
for b in $batches; do
    echo "$(date '+%F %T') === batch $b: ${batch[$b]} ==="
    pids=()
    names=(${batch[$b]})
    for name in "${names[@]}"; do
        run "$name"
        sleep 20  # Stagger start-up (dataset mmap, CUDA init).
    done
    for i in "${!pids[@]}"; do
        if wait "${pids[$i]}"; then
            echo "$(date '+%F %T') done  ${names[$i]}"
        else
            echo "$(date '+%F %T') FAILED ${names[$i]} (exit $?), see $log_root/${names[$i]}.log"
            failed+=("${names[$i]}")
        fi
    done
done
echo "$(date '+%F %T') all batches finished; failed: ${failed[*]:-none}"
[[ ${#failed[@]} -eq 0 ]]
