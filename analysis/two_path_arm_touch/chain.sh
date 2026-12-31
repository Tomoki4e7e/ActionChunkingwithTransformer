#!/usr/bin/env bash
# ⑯ の学習（wandb online, act_sock_v4）→ 記録での評価。失敗したら out/chain.failed に理由。実機・コミットには触れない。
set -Eeuo pipefail
cd "$(dirname -- "$0")/../.."; T=analysis/two_path_arm_touch; O=$T/out; py=/home/airec/anaconda3/envs/env_inoue/bin/python; step=準備
echo $$ > $O/chain.pid; rm -f $O/chain.failed $O/*.done
trap 'echo "$(date "+%F %T") $step で失敗（行 $LINENO, 終了コード $?）" | tee $O/chain.failed' ERR
say() { echo "$(date '+%F %T') $*"; }
step=学習; say "学習 開始"; WANDB=1 WANDB_MODE=online WANDB_NAME=v4_twopath_s1_torquehide05_r2 ./train_sock_v4_two_path.sh > $O/train.log 2>&1
[[ -s $(ls -t log/sock_v4/off_nogeom_noattn_twopath/*/policy_epoch_16000_seed_0.ckpt | head -1) ]]; date '+%F %T' > $O/train.done; say "学習 終了"
step=評価; while pgrep -f "src/rt_control" > /dev/null; do sleep 60; done
export OMP_NUM_THREADS=3; for s in data predict score extra; do step="評価 $s"; $py -W ignore $T/$s.py; done
rm -f log/sock_v4/off_nogeom_noattn_twopath/*/policy_rolling.pt $O/cache_*.npy $O/hold.npz; date '+%F %T' > $O/eval.done; say "すべて終了"
