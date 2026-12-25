#!/usr/bin/env bash
# Runs run_eval.sh for each of the four trainings as soon as it has ended; one evaluation at a time, only with >= 8 GB RAM and >= 6 GB GPU memory free.
#   -> out/<name>.txt (complete when out/<name>.done exists)
cd "$(dirname -- "$0")/../.."
declare -A dir=([m1_geom_tokens]=off_surprise_progress_drop03_tacdrop03 [m2_nogeom]=off_nogeom [m3_nogeom_tokens]=off_nogeom_surprise_progress_drop03_tacdrop03 [m4_nogeom_noattn]=off_nogeom_noattn)
out=analysis/progress_act/out
while (( ${#dir[@]} )); do
    for name in "${!dir[@]}"; do
        run=$(ls -d log/sock_v4/${dir[$name]}/*/ 2>/dev/null | tail -1)
        [[ -n $run && -f $run/policy_best.ckpt && -f $run/policy_epoch_16000_seed_0.ckpt ]] || continue      # policy_best is written last
        until (( $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) >= 8 && $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) >= 6000 )); do sleep 30; done
        analysis/progress_act/run_eval.sh "$run/policy_epoch_16000_seed_0.ckpt" $name > $out/$name.txt 2>&1
        date > $out/$name.done; unset "dir[$name]"
    done
    sleep 30
done
