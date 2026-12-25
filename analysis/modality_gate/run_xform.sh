#!/bin/bash
# stage 1 + 1b again with the touch through ④'s empty-close pattern removal (EMPTY_XFORM=1 -> out_xform/)
cd "$(dirname "$0")/../.."
export EMPTY_XFORM=1
R="systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 env OMP_NUM_THREADS=3 EMPTY_XFORM=1 /home/airec/anaconda3/envs/env_inoue/bin/python analysis/modality_gate"
$R/stage1.py fit && $R/stage1.py evaluate && $R/pplus.py fit && $R/pplus.py evaluate
