#!/usr/bin/env bash
cd /home/airec/catkin_ws/src/inoue/ActionChunkingwithTransformer
for m in "m4 log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt" "m13 log/sock_v4/off_nogeom_noattn_handsplit/20261223_0721_38/policy_epoch_16000_seed_0.ckpt" "off16k log/sock_v4/rgb_full_aug_d2_geom_w10_backbone_p03_camgeom_tacaug_sceneshift_empty_both_offset/20261218_2350_54/policy_epoch_16000_seed_0.ckpt"; do
  set -- $m
  OMP_NUM_THREADS=3 systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 /home/airec/anaconda3/envs/env_inoue/bin/python -W ignore analysis/modality_gate/agg_compare.py $2 $1 selfclose 2>&1 | grep -v "param\|KL"
done
date
