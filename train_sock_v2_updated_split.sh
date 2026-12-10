#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")"

python_bin=/home/airec/anaconda3/envs/env_inoue/bin/python
variants=(mask_luma background_aug full_background_aug)
log_root=./log/sock_v2_updated_split

"$python_bin" - "${variants[@]}" <<'PY'
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

key = "sock_regrasping_dataset_v2"
splits = yaml.safe_load(Path("dataset/raw_data/dataset_Inoue.yaml").read_text())[key]
for split, count in (("train", 40), ("test", 20), ("eval", 11)):
    episodes = splits[split]
    if len(episodes) != count:
        sys.exit(f"{split}: expected {count} episodes, found {len(episodes)}")
    lengths = [row["end"] - row["start"] for row in episodes.values()]
    for variant in sys.argv[1:]:
        folder = Path("dataset/prepro_data") / f"{key}_{variant}" / split
        np.testing.assert_array_equal(np.load(folder / "episode_end.npy"), np.cumsum(lengths))
        for filename in ("camera_right.npy", "robot_states.npy"):
            data = np.load(folder / filename, mmap_mode="r")
            if data.shape[:2] != (count, max(lengths)):
                sys.exit(f"Unexpected episode dimensions in {folder / filename}: {data.shape}")
        if variant != "mask_luma":
            mask = np.load(folder / "camera_right_background.packbits.npy", mmap_mode="r")
            if mask.shape != (count, max(lengths), 240, 40):
                sys.exit(f"Unexpected background mask dimensions in {folder}: {mask.shape}")
    print(f"{split}: {count} episodes, {sum(lengths)} frames", flush=True)

if not torch.cuda.is_available():
    sys.exit("CUDA device 0 is unavailable. Run this script in the workstation GPU terminal.")
torch.ones(1, device="cuda:0").sum().item()
print(f"Training on {torch.cuda.get_device_name(0)}", flush=True)
PY

export MPLBACKEND=Agg
export WANDB_MODE=offline
for variant in "${variants[@]}"; do
    echo "Training $variant"
    "$python_bin" -u src/imitate_episodes.py \
        --dataset_dir "./dataset/prepro_data/sock_regrasping_dataset_v2_${variant}" \
        --ckpt_dir "$log_root/$variant" \
        --policy_class ACT --image_mode sock_foot_luma --state_dim 216 \
        --chunk_size 50 --batch_size 8 --lr 3e-5 --num_epochs 1000 \
        --seed 0 --device 0 --wandb
done
