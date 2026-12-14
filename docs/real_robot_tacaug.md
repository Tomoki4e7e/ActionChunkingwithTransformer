# 実機実験:触覚の接触強度の拡張(tacaug)モデル(2026-12-14)

camgeom(`docs/rgb_aug_progress.md` §7.11)に、触覚の接触強度の拡張(§7.12)を加えたモデルを実機で評価する。
CAM16K は左腕が位置に応じて伸びるようになった。一方で、右は左の把持の感触が弱いと腕を伸ばさず、はき口より 30〜40px 下(足の裏側)で閉じていた。
今回の主な確認点は、**10〜15cm で右腕が位置に応じて伸び、はき口の近くの右側面を掴めるか**。あわせて、近い位置と左の把持が悪くなっていないかを見る。

コマンドはすべて `ActionChunkingwithTransformer/` で実行する。

## 0. 準備

```bash
cd ~/catkin_ws/src/inoue/ActionChunkingwithTransformer

L=log/sock_v4
TAC=$L/rgb_full_aug_d2_geom_w10_backbone_p03_camgeom_tacaug/20261213_1837_30
TACLAST=$TAC/policy_last.ckpt                  # 本命:初期動作 test/eval 0.99/0.90、実機の入力での右の計画 0.74/0.82/0.81
TAC12K=$TAC/policy_epoch_12000_seed_0.ckpt     # 次点:右の計画 0.79/0.86/0.92。初期動作は低い(0.79/0.66)
CAM16K=$L/rgb_full_aug_d2_geom_w10_backbone_p03_camgeom/20261212_0057_13/policy_epoch_16000_seed_0.ckpt  # 前回の基準

nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
pgrep -af rt_control
```

- XELA のサーバー(`ws://127.0.0.1:5000`、`5001`)を起動しておく。
- 制御の設定は前回と同じにする:時間方向のアンサンブル 0.01、10Hz、600ステップ。
- 靴下の位置は、なるべくデモと同じ見た目に合わせる。前回まで、実機の「5cm」は、はき口がデモより約13px 上にあった(デモの 7.5cm 相当、§7.12)。

## 1. 実行コマンド

run 名は `eval_<モデル>_normal_<位置>cm_<番号>` にする。

```bash
POS=10      # 5 / 7.5 / 10 / 12.5 / 15
N=01
python3 src/rt_control_ACT.py --xela --ckpt_path $TACLAST \
--temporal-agg --temporal-agg-steps 1 --temporal-agg-weight 0.01 --control_freq 10 --steps 600 --device 0 \
--save-inputs --execute --output output/online/eval_taclast_normal_${POS}cm_${N}
```

次点は `--ckpt_path $TAC12K`、`--output output/online/eval_tac12k_normal_${POS}cm_${N}`。

## 2. 実施順(目安 26 run)

| 順 | モデル | 位置 | 回数 | 目的 |
|---|---|---|---|---|
| 1 | TACLAST | 10・12.5・15cm | 各3 | 本題:右腕が伸び、はき口の近くを掴めるか |
| 2 | TACLAST | 5・7.5cm | 各2 | 近い位置で悪くなっていないか(CAM16K は 5cm 2/4) |
| 3 | TAC12K | 10・12.5・15cm | 各3 | 1 で右がまだ届かない場合 |
| 4 | TAC12K | 5・7.5cm | 各2 | 同上 |

- 1 で、左の把持より前に左グリッパーが空中で閉じる失敗が続いたら、メモに残す。このモデルは、オフラインで閉じる時刻が 2〜3フレーム早くなっている。
- 左が掴めていないのに、右が持ち替えに来る場合も、メモに残す。

## 3. 記録すること(run ごと)

| run 名 | リーチ | 左把持 | 右持ち替え(どこを掴んだか) | 着衣 | メモ |
|---|---|---|---|---|---|
| eval_taclast_normal_10cm_01 | | | | | |

## 4. 実験後の解析

```bash
# 成否の集計
python src/real_run_summary.py \
  --runs 'output/online/eval_taclast*' 'output/online/eval_tac12k*' 'output/online/eval_camgeom16k*' 'output/online/eval_none_normal_*cm*' \
  --label camgeom_tacaug/20261213_1837_30/policy_last=TACLAST camgeom_tacaug/20261213_1837_30/policy_epoch_12000=TAC12K \
          camgeom/20261212_0057_13/policy_epoch_16000=CAM16K rgb_tactile_token/=NONE \
  --out output/real_eval/tacaug_1214.csv

# マスクの作成(右グリッパーとはき口の位置関係に使う。1 run 約1分)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python src/prepare_online_eval.py --runs output/online/eval_camgeom16k* output/online/eval_tac* --out dataset/online_eval/v4_rgb

# 右を閉じ始めた時点の、右グリッパーとはき口の縦の距離(rdy、デモは -9〜-17px、CAM16K は -30〜-40px)
python output/camgeom_real_1213/rclose.py output/camgeom_real_1213/rclose_1214.csv

# 実機の入力での右の計画(今回の run の入力も、各モデルにそのまま入れる)
python src/regrasp_reach_eval.py --ckpt $CAM16K $TACLAST $TAC12K --real 'output/online/eval_tac*_normal_*cm_*' \
  --splits test --out output/regrasp_reach/tacaug_real_1214
```

判定の目安:

- 遠い位置で、右を閉じたときの右腕の射影(§7.12 の `rproj.py`)が 0.5 から 0.8 以上に上がること。
- rdy が -20px より小さくなること(はき口の近くを掴む)。
- 右の把持が続く run が増えること。左の把持(10秒以上)が CAM16K より減らないこと。

## 5. 参考

- オフラインの評価結果:`docs/rgb_aug_progress.md` §7.12、`output/geom_aux/w10_backbone_p03_camgeom_tacaug/`
- 前回の実機の手順:`docs/real_robot_camgeom.md`
