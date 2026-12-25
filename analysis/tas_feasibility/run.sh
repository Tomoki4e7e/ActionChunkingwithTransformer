R="systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 nice -n 15 /home/airec/anaconda3/envs/env_inoue/bin/python -W ignore"; export CUDA_VISIBLE_DEVICES=
SKIP=3 $R stall.py m4 1 tas0 tas1 f5 f10 f20 f40; $R sweep.py selfclose; echo FINISHED
