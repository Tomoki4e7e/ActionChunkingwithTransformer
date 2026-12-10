#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin="${ACT_PYTHON:-/home/airec/anaconda3/envs/env_inoue/bin/python}"
version=v2
log_group=sock_v2_updated_split
variant=rgb_color_background
for option in "$@"; do
    case "$option" in
        --include-v1) version=v1_v2; log_group=sock_v1_v2 ;;
        --lab-chroma) variant=rgb_lab_background ;;
        *) echo "Usage: $0 [--include-v1] [--lab-chroma]" >&2; exit 2 ;;
    esac
done
dataset="dataset/prepro_data/sock_regrasping_dataset_${version}_${variant}"
logs="log/${log_group}/${variant}_tactile_token"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MPLBACKEND=Agg
if [[ ! -f "$dataset/dataset.json" ]]; then
    "$python_bin" -u src/prepare_sock_v2_rgb_color_background.py "$@"
fi
"$python_bin" -u src/imitate_episodes.py \
    --dataset_dir "$dataset" --ckpt_dir "$logs" --policy_class ACT \
    --image_mode rgb --state_dim 216 --separate_tactile_token --chunk_size 50 \
    --batch_size 8 --lr 3e-5 --num_epochs 1000 --seed 0 --device 0
