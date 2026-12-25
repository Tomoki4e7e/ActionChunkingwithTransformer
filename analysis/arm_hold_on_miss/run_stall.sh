CUDA_VISIBLE_DEVICES= SKIP=$SKIP systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 nice -n 15 /home/airec/anaconda3/envs/env_inoue/bin/python -W ignore stall.py "$@"
