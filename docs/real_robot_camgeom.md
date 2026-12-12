# 実機実験:camgeom モデル(2026-12-12)

拡張の幾何変換をカメラの実測のずれに合わせたモデル(`docs/rgb_aug_progress.md` §7.11)を実機で評価する。
これまでのモデルは、遠い位置(10cm 以上)で左腕が伸びず、5cm と同じ姿勢で左を閉じていた。
今回の主な確認点は、**10〜15cm で左腕が位置に応じて伸び、左の把持が続くか**。

コマンドはすべて `ActionChunkingwithTransformer/` で実行する。

## 0. 準備

```bash
cd ~/catkin_ws/src/inoue/ActionChunkingwithTransformer

L=log/sock_v4
CAM=$L/rgb_full_aug_d2_geom_w10_backbone_p03_camgeom/20261212_0057_13
CAM16K=$CAM/policy_epoch_16000_seed_0.ckpt     # 本命:位置ゲイン最大(train 0.73 / test 0.96)。右の早閉じに注意
CAMLAST=$CAM/policy_last.ckpt                  # 次点:位置ゲイン 0.52 / 0.46、右の閉じる判断 0.93
NONE=$L/rgb_tactile_token/20261209_1830_13/policy_last.ckpt   # 基準(必要なときだけ)

# 確認:GPU が空いているか、ほかの制御プログラムが動いていないか
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
pgrep -af rt_control
```

- 2つのチェックポイントは、どちらも `rt_control_ACT_xela.py` の読み込み処理(`ChunkPolicy`)で読めることを確認済み。
- XELA のサーバー(`ws://127.0.0.1:5000`、`5001`)を起動しておく。
- 制御の設定は、これまでの評価(`docs/commands.md`)と同じにする:時間方向のアンサンブル 0.01、10Hz、600ステップ。

## 1. 実行コマンド

run 名は `eval_<モデル>_normal_<位置>cm_<番号>` にする。解析スクリプトは、名前の `_<位置>cm` から位置を読む。

### 1-1. CAM16K(本命)

```bash
POS=10      # 5 / 7.5 / 10 / 12.5 / 15
N=01
python3 src/rt_control_ACT.py --xela --ckpt_path $CAM16K \
--temporal-agg --temporal-agg-steps 1 --temporal-agg-weight 0.01 --control_freq 10 --steps 600 --device 0 \
--save-inputs --execute --output output/online/eval_camgeom16k_normal_${POS}cm_${N}
```

### 1-2. CAMLAST(次点)

```bash
POS=10
N=01
python3 src/rt_control_ACT.py --xela --ckpt_path $CAMLAST \
--temporal-agg --temporal-agg-steps 1 --temporal-agg-weight 0.01 --control_freq 10 --steps 600 --device 0 \
--save-inputs --execute --output output/online/eval_camgeomlast_normal_${POS}cm_${N}
```

### 1-3. NONE(基準。同じ日の条件で比べたいときだけ)

```bash
POS=10
N=01
python3 src/rt_control_ACT.py --xela --ckpt_path $NONE \
--temporal-agg --temporal-agg-steps 1 --temporal-agg-weight 0.01 --control_freq 10 --steps 600 --device 0 \
--save-inputs --execute --output output/online/eval_none_normal_1212_${POS}cm_${N}
```

## 2. 実施順(目安 30 run)

| 順 | モデル | 位置 | 回数 | 目的 |
|---|---|---|---|---|
| 1 | CAM16K | 10・12.5・15cm | 各3 | 本題:遠い位置で左腕が伸び、左の把持が続くか |
| 2 | CAM16K | 5・7.5cm | 各2 | 近い位置で悪くなっていないか(スクラッチ 16k は 6/6 成功) |
| 3 | CAMLAST | 10・12.5・15cm | 各3 | 16k で右が早く閉じる場合の代わり |
| 4 | CAMLAST | 5・7.5cm | 各2 | 同上 |

- 1 で遠い位置の左把持がまったく成功しない場合は、3 を先に行う。
- 1 の途中で、右グリッパーが左の把持の前に閉じる失敗が続いた場合も、3 に切り替える。
- 200ステップ未満で止めた run は、集計から自動で除かれる。止めた理由はメモに残す。

## 3. 記録すること(run ごと)

| run 名 | リーチ | 左把持 | 右持ち替え | 着衣 | メモ(止めた理由、目で見た様子) |
|---|---|---|---|---|---|
| eval_camgeom16k_normal_10cm_01 | | | | | |

下の解析スクリプトで、次の値は自動で出る。手で記録するのは、上の表の成否とメモだけでよい。

- 左を閉じた時刻(Lclose)と右を閉じた時刻(Rclose)
- 左・右の把持が続いたか(左は10秒以上、右は2秒以上)
- 左を閉じたときの腕の伸び(proj)
- 実際に動いた軌道の位置ゲイン(exec_gain)

## 4. 実験後の解析

### 4-1. 成否の集計(数秒)

```bash
python src/real_run_summary.py \
  --runs 'output/online/eval_camgeom*' 'output/online/eval_none_normal_*cm*' 'output/online/eval_p03t0_16000_normal_*' \
  --label camgeom/20261212_0057_13/policy_epoch_16000=CAM16K camgeom/20261212_0057_13/policy_last=CAMLAST \
          rgb_tactile_token/=NONE statedrop_scratch_p03_t0/=SCR16k \
  --out output/real_eval/camgeom_1212.csv
```

これまでの値(同じスクリプトで再計算済み):

| モデル | 遠い位置の左把持(10秒以上) | 遠い位置の右把持 | 左を閉じたときの proj(10 / 12.5 / 15cm) | exec_gain |
|---|---|---|---|---|
| NONE | 7/16 | 6/16 | 0.48 / 0.43 / 0.51 | 0.49 |
| SCR16k | 0/10 | 0/10 | -0.20 / -0.16 / -0.05 | 0.26 |
| デモ | — | — | 0.47 / 0.89 / 1.00 | 1 |

- proj は、左を閉じたときの腕の姿勢を、デモの「5cm で閉じる姿勢 → 15cm で閉じる姿勢」の軸に射影した値。5cm と同じ姿勢なら 0、15cm と同じなら 1。
- 判定の目安:遠い位置の proj が 0 から明らかに離れ、位置とともに大きくなること。exec_gain が SCR16k の 0.26 を超え、NONE の 0.49 に近づくこと。そのうえで左把持の成功数を見る。

### 4-2. 画像から位置を読んでいるか(実機の画像で、数分)

```bash
python src/position_readout_eval.py --ckpt $NONE $CAM16K $CAMLAST \
  --splits train --online 'output/online/eval_*normal*cm*' --out output/position_readout/camgeom_real_1212
```

- `--online` の run は、run.json のチェックポイントが一致するモデルだけに使われる。
- `summary.csv` の source=online の行で、gain を見る(NONE は実機の画像で 1.38)。

### 4-3. 注目点(マスクの作成に 1 run 約1分)

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python src/prepare_online_eval.py --runs output/online/eval_camgeom* --out dataset/online_eval/v4_rgb
# マスクの確認:dataset/online_eval/v4_rgb/sheets/<run>.jpg

python src/attention_eval.py --ckpt $NONE $CAM16K $CAMLAST \
  --dataset_dir dataset/online_eval/v4_rgb --split online --stride 5 --out output/attention_eval/online_camgeom_1212
```

- `summary.csv` の interaction_lift(はき口とグリッパーの接触部分への注目度)と centroid_spread_px(段階ごとの注目点のばらつき)を、test の結果(`output/geom_aux/w10_backbone_p03_camgeom/attention_test/`)と比べる。

## 5. 参考

- オフラインの評価結果:`docs/rgb_aug_progress.md` §7.11、`output/geom_aux/w10_backbone_p03_camgeom/`
- 以前のモデルの実機結果:同 §7.5〜7.7
