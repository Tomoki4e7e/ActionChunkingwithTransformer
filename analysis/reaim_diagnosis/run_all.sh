#!/usr/bin/env bash
# Diagnostics 3-5 for OFF16K, ④, ⑥, ⑦, ⑧, one at a time, 6 GB memory cap -> out/<name>_<mode>.txt
cd "$(dirname -- "$0")/../.."; export OMP_NUM_THREADS=3
declare -A ck=([off]=off [m4_nogeom_noattn]=off_nogeom_noattn [m6_nogeom_noattn_tacdrop]=off_nogeom_noattn_tacdrop03 [m7_nogeom_noattn_handdrop03]=off_nogeom_noattn_handdrop03 [m8_nogeom_noattn_tacdrop01]=off_nogeom_noattn_tacdrop01)
for name in m4_nogeom_noattn off m6_nogeom_noattn_tacdrop m7_nogeom_noattn_handdrop03 m8_nogeom_noattn_tacdrop01; do
    c=${ck[$name]}; [[ $c != off ]] && c=$(ls log/sock_v4/$c/*/policy_epoch_16000_seed_0.ckpt | tail -1)
    for m in probe swap regrasp; do
        [[ -s analysis/reaim_diagnosis/out/${name}_$m.txt ]] && continue
        systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 /home/airec/anaconda3/envs/env_inoue/bin/python -W ignore analysis/reaim_diagnosis/diagnose.py $m "$c" $name 2>&1 | grep -v "param\|KL" > analysis/reaim_diagnosis/out/${name}_$m.txt.tmp
        mv analysis/reaim_diagnosis/out/${name}_$m.txt.tmp analysis/reaim_diagnosis/out/${name}_$m.txt
    done
done
date > analysis/reaim_diagnosis/out/all.done
