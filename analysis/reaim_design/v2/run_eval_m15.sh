#!/usr/bin/env bash
# All comparisons of ⑮ with ④ (README stage 3b), on the CPU only (cpu_eval.py), in parallel with robot trials (owner, 2026-12-24). -> v2/out/m15_eval.txt, m15_eval.done
# Limits: one process, 2 threads on the efficiency cores 16-19, lowest priority, at most 6 GB and no swap, no GPU. A restart skips the finished steps (out/m15_steps/).
cd "$(dirname -- "$0")/../../.."; V=analysis/reaim_design/v2; PY=/home/airec/anaconda3/envs/env_inoue/bin/python; PA=analysis/progress_act/out
c=$(ls log/sock_v4/off_nogeom_noattn_nearshift/*/policy_epoch_16000_seed_0.ckpt 2>/dev/null | tail -1); [ -n "$c" ] || { echo "no epoch 16000 checkpoint"; exit 1; }
exec 9> $PA/.eval.lock; flock 9
export OMP_NUM_THREADS=2 BATCH=8 PYTHONUNBUFFERED=1
{ date; echo "ckpt $c"
  systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 taskset -c 16-19 ionice -c 3 nice -n 19 $PY -W ignore $V/cpu_eval.py m15 $c $1 2>&1 | grep -v "param\|KL"; echo "exit ${PIPESTATUS[0]}"
  tail -3 $V/d1/m4/out/d1.txt; date; } >> $V/out/m15_eval.txt
touch $V/out/m15_eval${1:+_part2}.done
