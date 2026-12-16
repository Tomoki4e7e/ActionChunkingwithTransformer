
```
L=log/sock_v4

NONE=$L/rgb_tactile_token/20261209_1830_13/policy_last.ckpt              # 拡張なし(基準)
D2=$L/rgb_full_aug_d2_tactile_token/20261210_1345_30/policy_last.ckpt    # 全部入り+D-2(本命)
CONT=$L/rgb_full_aug_cont_tactile_token/20261210_1345_51/policy_last.ckpt # 全部入り、D-2 なし(余裕があれば)
P03T0=$L/rgb_full_aug_d2_statedrop_p03_t0/20261211_0200_04/policy_last.ckpt # 継続学習
SCRATCH_RUN=$L/rgb_full_aug_d2_statedrop_scratch_p03_t0/20261211_0849_22
P03T0_SCRATCH=$SCRATCH_RUN/policy_last.ckpt # スクラッチ学習の終了後に生成
P03T0_16000=$SCRATCH_RUN/policy_epoch_16000_seed_0.ckpt

python3 src/rt_control_ACT.py --xela --ckpt_path $D2 \
--temporal-agg --temporal-agg-steps 1 --temporal-agg-weight 0.01 --control_freq 10 --steps 600 --device 0 \
--save-inputs --execute --output output/online/eval_d2_normal_01

python3 src/rt_control_ACT.py --xela --ckpt_path $NONE \
--temporal-agg --temporal-agg-steps 1 --temporal-agg-weight 0.01 --control_freq 10 --steps 600 --device 0 \
--save-inputs --execute --output output/online/eval_none_normal_01

python3 src/rt_control_ACT.py --xela --ckpt_path $CONT \
--temporal-agg --temporal-agg-steps 1 --temporal-agg-weight 0.01 --control_freq 10 --steps 600 --device 0 \
--save-inputs --execute --output output/online/eval_cont_normal_01

python3 src/rt_control_ACT.py --xela --ckpt_path $P03T0 \
--temporal-agg --temporal-agg-steps 1 --temporal-agg-weight 0.01 --control_freq 10 --steps 600 --device 0 \
--save-inputs --execute --output output/online/eval_p03t0_normal_01

python3 src/rt_control_ACT.py --xela --ckpt_path $P03T0_16000 \
--temporal-agg --temporal-agg-steps 1 --temporal-agg-weight 0.01 --control_freq 10 --steps 600 --device 0 \
--save-inputs --execute --output output/online/eval_p03t0_16000_normal_5cm_01

```


実機データの評価
  
  # 1) 変換:SAM2 でマスクを作り、評価用のデータにする(1 run あたり約1分)

  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    python src/prepare_online_eval.py \
    --runs output/online/eval_* \
    --out dataset/online_eval/v4_rgb

  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    python src/prepare_online_eval.py \
    --runs output/online/eval_p03t0_normal_* \
    --out dataset/online_eval/v4_rgb
 
  # 2) マスクの確認:dataset/online_eval/v4_rgb/sheets/<run>.jpg
 
  # 3) 評価
  python src/sensitivity_eval.py --fill swap --ckpt $NONE $D2 $CONT \
    --dataset_dir dataset/online_eval/v4_rgb --split online --stride 5 --out output/sensitivity_eval/online
  python src/attention_eval.py --heat decoder --ckpt $NONE $D2 $CONT \
    --dataset_dir dataset/online_eval/v4_rgb --split online --stride 5 --out output/attention_eval/online

CKPT=log/sock_v4/rgb_tactile_token/20261209_1830_13/policy_best.ckpt
  ALPHA=0.5628591
 
  1. 実機のセンサー入力でshadow推論する（指令送信なし）
 
  python3 src/rt_control_ACT.py --xela --ckpt_path "$CKPT" \
    --aac-mode shadow --aac-motion-alpha "$ALPHA" --aac-max-chunk-size 5 \
    --adoption_length 5 --control_freq 10 --device 0
 
  固定長5で推論しながら、AACが選ぶ長さを output/online/act_xela_<日時>/aac.jsonl に記録します。
 
  2. AACが選んだ長さで実機に指令を送る
 
  python3 src/rt_control_ACT.py --xela --ckpt_path "$CKPT" \
    --aac-mode adaptive --aac-motion-alpha "$ALPHA" --aac-max-chunk-size 5 \
    --control_freq 10 --device 0 --execute

  python3 src/rt_control_ACT.py --xela --ckpt_path "$NONE" \
    --aac-mode adaptive --aac-motion-alpha "$ALPHA" --aac-max-chunk-size 50 \
    --control_freq 10 --steps 600 --device 0 \
    --save-inputs --execute --output output/online/eval_none_aac_5cm_01

## 補助損失(幾何量の予測、docs/rgb_aug_progress.md §7.9)

```bash
nohup ./train_sock_v4_geom.sh > log/sock_v4/geom_w10_backbone.log 2>&1 &
ALLOW_PARALLEL=1 GEOM_SOURCE=memory nohup ./train_sock_v4_geom.sh > log/sock_v4/geom_w10_memory.log 2>&1 &
```

## 実験前:はき口の高さの確認(デモとのずれ)

```bash
# ロボット用コンテナ内(カメラの映像を約 1 秒ごとに測定。Ctrl-C で終了。ロボットには何も送らない)
python3 src/check_sock_height.py --pos 5
# 記録済みの run(env_inoue)
python src/check_sock_height.py --runs 'output/online/eval_ss16k*'
```

OK = デモ平均から 3px 以内、RANGE = デモの範囲内、NG = 範囲外。画像は `output/sock_height/`。

## `--save-inputs` の保存内容

- `inputs/<step>.png`:モデル入力の画像(320×240、RGB)。
- `raw_state.csv`:フィルタ前の関節角 18、外部トルク 18、触覚 180(can0 = 右、can1 = 左の順)。`step` は `inference.csv` と同じ番号。フィルタの準備中(最初の 29 回と、入力が途切れた後)は -1。
- `inference.csv` の `observed_*` は従来どおりフィルタ後の値(過去だけを使う savgol)。学習データ(`prepare_sock_v4_rgb.py`)は前後を使う savgol なので、学習に使うときは `raw_state.csv` からかけ直す。
- `raw_state.csv` が付くのは `rt_control_ACT.py --xela`(`rt_control_ACT_xela.py`)だけ。マスク入力の制御器は対象外。
