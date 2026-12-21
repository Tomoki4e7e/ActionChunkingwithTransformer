P=/home/airec/anaconda3/envs/env_inoue/bin/python; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
for v in free contact7 weak; do $P -W ignore train.py $v || exit 1; done; $P -W ignore evaluate.py > out/evaluate.txt 2>&1; cat out/evaluate.txt
