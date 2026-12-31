#!/usr/bin/env bash
# ①(pc4) と ②(s1) を同時に学習（wandb は offline 記録）→ 両方終わってから記録での評価。評価の失敗などは out/chain.failed に理由を書く。実機・コミットには触れない。
#   setsid nohup analysis/arm_touch_features/chain.sh > analysis/arm_touch_features/out/chain.log 2>&1 < /dev/null &
set -Eeuo pipefail
cd "$(dirname -- "$0")/../.."
A=analysis/arm_touch_features; O=$A/out; py=/home/airec/anaconda3/envs/env_inoue/bin/python; step=準備
echo $$ > $O/chain.pid; rm -f $O/chain.failed $O/*.done
trap 'echo "$(date "+%F %T") $step で失敗（行 $LINENO, 終了コード $?）。$O/chain.log と $O/train_*.log を参照" | tee $O/chain.failed' ERR
say() { echo "$(date '+%F %T') $*"; }
ckpt() { ls -t log/sock_v4/off_nogeom_noattn_armtouch_$1/*/policy_epoch_16000_seed_0.ckpt | head -1; }
(( $(df --output=avail -BG . | tail -1 | tr -dc 0-9) >= 12 ))
train() {   # 片方が失敗しても、もう片方は続ける
  if WANDB=1 FEATURES=$1 ./train_sock_v4_arm_touch.sh > $O/train_$1.log 2>&1 && [[ -s $(ckpt $1) ]]; then date '+%F %T' > $O/train_$1.done; say "学習 $1 終了 $(ckpt $1)"
  else say "学習 $1 失敗。$O/train_$1.log を参照" | tee $O/train_$1.failed; fi
}
step=学習; rm -f $O/train_*.failed; say "学習 pc4 と s1 を同時に開始"
train pc4 & train s1 &
( while sleep 600; do echo "$(date '+%F %T') 空きRAM $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MB, $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"; done > $O/mem.log ) & watch=$!
wait %1 %2; kill $watch
models=(); [[ ! -e $O/train_pc4.done ]] || models+=("①pc4=$(ckpt pc4)"); [[ ! -e $O/train_s1.done ]] || models+=("②s1=$(ckpt s1)")
(( ${#models[@]} ))
step=評価
while pgrep -f "src/rt_control" > /dev/null; do sleep 60; done      # 実機の試行中はGPUの評価をしない
say "評価 開始"; export OMP_NUM_THREADS=3
$py -W ignore $A/data.py
$py -W ignore $A/predict.py ④=log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt ⑬=log/sock_v4/off_nogeom_noattn_handsplit/20261223_0721_38/policy_epoch_16000_seed_0.ckpt "${models[@]}"
$py -W ignore $A/score.py
rm -f $O/cache_*.npy; date '+%F %T' > $O/eval.done; say "すべて終了"
