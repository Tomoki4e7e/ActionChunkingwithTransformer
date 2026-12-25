#!/usr/bin/env bash
# After off_nogeom_noattn has been trained AND evaluated: image features, stages, progress and touch prediction from that policy (neither geometry loss nor attention
# guidance anywhere), then the policy with the two tokens, also without both losses; the other settings as the other token policies. Its offline evaluation follows.
set -euo pipefail
cd "$(dirname -- "$0")"
out=analysis/progress_act/out; base=log/sock_v4/off_nogeom_noattn; with=${CKPT_DIR:-log/sock_v4/off_nogeom_noattn_surprise_progress_drop03_tacdrop03}; tokens=${TOKENS:-log/progress_tokens/nogeom_noattn}; feat=feat_nogeom_noattn
python=/home/airec/anaconda3/envs/env_inoue/bin/python
export ALLOW_PARALLEL=1 GEOM=0 ATTN=0 EPOCHS=${EPOCHS:-16001} OMP_NUM_THREADS=4
free_ram() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
if [[ ${SMOKE:-0} != 1 ]]; then
    until [[ -f $out/m4_nogeom_noattn.done ]]; do
        systemctl --user is-active -q act-auto-eval || { echo "the evaluation of the base policy ended without a result"; exit 1; }
        sleep 30
    done
    grep -q "reach m4_nogeom_noattn peak" $out/m4_nogeom_noattn.txt || { echo "the evaluation of the base policy is incomplete"; exit 1; }
    ckpt=$(realpath "$(ls -t "$base"/*/policy_epoch_16000_seed_0.ckpt | head -1)")
    until (( $(free_ram) >= 10 )); do sleep 30; done
    for _ in 1 2 3 4 5; do log=$("$python" -W ignore src/progress_tokens.py extract "$feat" "$ckpt"); echo "$log"; grep -q '^complete' <<< "$log" && break; done
    "$python" -W ignore src/progress_tokens.py fit "$tokens" "$feat" "$ckpt"
    while (( $(pgrep -fc "python src/(imitate_episodes|train_progress_tokens).py --dataset_dir" || true) > 7 )); do sleep 30; done      # at most one other training (main process + 4-6 workers)
fi
TOKENS=$tokens CKPT_DIR=$with ./train_sock_v4_progress_tokens.sh
[[ ${SMOKE:-0} == 1 ]] && exit 0
while pgrep -f "analysis/progress_act/evaluate.py" > /dev/null || (( $(free_ram) < 8 )); do sleep 20; done
analysis/progress_act/run_eval.sh "$(ls -t "$with"/*/policy_epoch_16000_seed_0.ckpt | head -1)" m5_nogeom_noattn_tokens > $out/m5_nogeom_noattn_tokens.txt 2>&1
date > $out/m5_nogeom_noattn_tokens.done
