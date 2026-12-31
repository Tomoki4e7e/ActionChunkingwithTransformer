#!/usr/bin/env bash
# 学習が2本とも終わったら（または失敗したら）、残りの wandb 記録を act_sock_v4 へ送る。学習には触れない。
cd "$(dirname -- "$0")/../.."; O=analysis/arm_touch_features/out
for f in pc4 s1; do until [[ -e $O/train_$f.done || -e $O/train_$f.failed ]]; do sleep 60; done; done
sleep 30
for r in log/sock_v4/off_nogeom_noattn_armtouch_*/*/wandb/offline-run*/; do for i in 1 2 3; do /home/airec/anaconda3/envs/env_inoue/bin/wandb sync "$r" && break; sleep 60; done; done
/home/airec/anaconda3/envs/env_inoue/bin/python analysis/arm_touch_features/wandb_check.py; date
