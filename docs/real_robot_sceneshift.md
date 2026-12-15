# 実機実験:人体と衣服を動かす拡張(scene shift)モデル SS16K(2026-12-15)

> **重要(12-15):この手順書の前提を訂正する。** 12-14 までの実機実験では、左右の joint_6 が一度も指令で動いていなかった。
> `rt_control_ACT_xela.py` が、joint_6 を担当外の腕の制御器(`both_arms_online_joint_trajectory_controller`)へ送っていたため。
> 正しい担当は、joint_7 と同じ `both_wrists_online_joint_impedance_controller`。コードは修正済み。12-15 の `eval_ss16k_normal_5cm_01〜03` で、joint_6 が指令に追従することを確認した(観測/指令の傾き:左 0.94〜1.03、右 0.99〜1.04。平均の差:左 0.8〜1.2°、右 1.8〜2.0°)。
>
> - **最初に動作確認をする**:修正後は joint_6 が初めて動く。人のいない状態で短く走らせ、緊急停止を用意する。
>   `inference.csv` の `observed_5`・`observed_14` が `predicted_5`・`predicted_14` に付いて動くことを確かめる。
> - **前回の実機の値は基準に使えない**(§6 の「前回」の列を含む)。TAC12K も修正後のコードで、SS16K と同じ位置・同じ回数で走らせ直す。
> - 以下の「joint_6 の追従不足」「定常の遅れ 約5°」は誤り。**§7.1 の補正は使わない。** 修正後の追従誤差を測ってから要否を決める。

## 0. 背景と確認点

TAC モデルに、人体と衣服を動かす拡張(scene shift、`docs/rgb_aug_progress.md` §7.13)を加えて学習した。そのエポック 16000 のチェックポイント(SS16K)を実機で評価する。

前回(TACLAST・TAC12K、`docs/real_robot_tacaug.md` §6)の結果:

- 5・7.5cm は 12/12 で把持できた。
- 右腕は位置に応じて伸びたが、はき口より下(足の下)で閉じて失敗する run が多かった。
- 15cm では左がほとんど閉じなかった(6 回中 4 回)。

オフラインで分かったこと(§6.4):

- 実機で閉じた位置は、デモより約 5px 下だった。
- そのうち、方策の計画によるものは約 2px。SS16K ではこれが約 1px 縮む見込み。
- 残りの約 3.5px は、joint_6 が指令の位置まで届かないことによる。これは今回のモデルでは変わらない。

**SS16K のオフラインの値(TAC との比較)**

| 指標 | SS16K | TAC12K / TACLAST |
|---|---|---|
| 実機の入力での右の計画の射影(5→15cm) | 0.65 / 0.73 / 1.00 / 1.11 / 1.11 | — |
| 右の計画の gain | 0.58 | 0.31 / 0.43 |
| rdy_plan(実機の入力) | -13.1 | -13.9 / -14.0 |
| 閉じる判断(veto_first) | 1.0 | 1.0 |
| 起動時の指標(test / eval) | 29/29、10/11 | — |

**今回の確認点**

1. 右腕が位置に応じて伸びる度合いが保たれる(または上がる)か。遠い位置の射影 ≥ 0.8 が目安。
2. 近い位置(5・7.5cm)と左の把持が悪くなっていないか。
3. 右の把持が続く run の割合。

**今回の実験で分からないこと**

- rdy の改善(約 1px)は、この回数では検出できない。実機の rdy の標準偏差は約 4.8px なので、15 run の平均でも誤差が ±1.2px ある。
- rdy は、悪化していないこと(-20px より下がらない)だけを確認する。
- 足の下に入る失敗が大きく減ることは期待しない。減らなければ、joint_6 の対処(§7)に進む。

コマンドはすべて `ActionChunkingwithTransformer/` で実行する。

## 1. 準備

```bash
cd ~/catkin_ws/src/inoue/ActionChunkingwithTransformer

L=log/sock_v4
SS=$L/rgb_full_aug_d2_geom_w10_backbone_p03_camgeom_tacaug_sceneshift/20261214_1751_06
SS16K=$SS/policy_epoch_16000_seed_0.ckpt   # 本命
SS12K=$SS/policy_epoch_12000_seed_0.ckpt   # 予備:読み出しの gain 1.25 が最良。実機の入力での右の gain は 0.35
TAC12K=$L/rgb_full_aug_d2_geom_w10_backbone_p03_camgeom_tacaug/20261213_1837_30/policy_epoch_12000_seed_0.ckpt  # 前回の基準

ls $SS16K $SS12K $TAC12K
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
pgrep -af rt_control     # 前の制御が残っていないこと
```

- XELA のサーバー(`ws://127.0.0.1:5000`、`5001`)を起動しておく。
- 制御の設定は前回と同じにする:時間方向のアンサンブル 0.01、10Hz、600 ステップ。
  - オフラインの解析で、アンサンブルの設定はずれにほぼ効かないと分かった。最新のチャンクだけにすると、閉じる時刻が不安定になる。
- joint_6 と joint_7 のインピーダンスは、変えない。

**靴下の置き方**

前回、実機の靴下はデモより 10〜15px 上にあった。15cm では、デモの範囲の外だった(靴下の上端 19.6px、下端 80px。デモは上端 ≥ 24.6px、下端 ≥ 94px)。

- なるべくデモと同じ見た目になるように置く。特に、15cm は靴下を浅くかぶせすぎないようにする。
- 置き方を毎回揃えるため、各位置の 1 回目の入力画像(`inputs/000000.png`)を前回の run と見比べる。

## 2. 実行コマンド

run 名は `eval_<モデル>_normal_<位置>cm_<番号>` にする。モデル名は `ss16k` とする。解析のスクリプトは、この名前で run を探す。

```bash
POS=5      # 5 / 7.5 / 10 / 12.5 / 15
N=01
python3 src/rt_control_ACT.py --xela --ckpt_path $SS16K \
--temporal-agg --temporal-agg-steps 1 --temporal-agg-weight 0.01 --control_freq 10 --steps 600 --device 0 \
--save-inputs --execute --output output/online/eval_ss16k_normal_${POS}cm_${N}
```

- 基準の TAC12K を同じ日に走らせるときは、`--ckpt_path $TAC12K`、`--output output/online/eval_tac12k_normal_${POS}cm_1215_${N}` とする。
  - 日付を入れるのは、前回の run と名前が重ならないようにするため。
- run の後、`output/online/<run>/run.json` の `ckpt_path` が意図したチェックポイントになっているかを確認する。前回は、1 本で名前とチェックポイントが食い違っていた。

## 3. 実施順(目安 21 run)

| 順 | モデル | 位置 | 回数 | 目的 |
|---|---|---|---|---|
| 1 | SS16K | 10・12.5・15cm | 各3 | 本題:右腕が伸び、はき口の近くを掴めるか |
| 2 | SS16K | 5・7.5cm | 各3 | 近い位置が悪くなっていないか(TAC は 12/12) |
| 3 | TAC12K | 10・12.5cm | 各1〜2 | 同じ日の靴下の置き方での基準(時間があれば) |
| 4 | SS12K | 10・12.5・15cm | 各2 | 1 で右腕が伸びないときだけ |

- 位置は 1 回ごとに変えて、置き方の癖が 1 つの位置に偏らないようにする(例:10 → 15 → 12.5 → 10 → …)。
- 左が掴めていないのに、右が持ち替えに来る場合は、メモに残す。
- 15cm で左が閉じない場合は、その時の靴下の位置(上端がどこにあるか)をメモに残す。

## 4. 記録すること(run ごと)

| run 名 | リーチ | 左把持 | 右持ち替え(どこを掴んだか:はき口の近く / 足の下 / 空振り) | 着衣 | メモ |
|---|---|---|---|---|---|
| eval_ss16k_normal_10cm_01 | | | | | |

右で掴んだ場所は、目で見て 3 つに分けて記録する。足の下に入った run は、解析の rdy と照らし合わせる。

## 5. 実験後の解析

```bash
# 成否の集計(触覚による接触の持続で判定)
python src/real_run_summary.py \
  --runs 'output/online/eval_ss16k*' 'output/online/eval_ss12k*' 'output/online/eval_tac12k*' 'output/online/eval_taclast*' \
  --label camgeom_tacaug_sceneshift/20261214_1751_06/policy_epoch_16000=SS16K \
          camgeom_tacaug_sceneshift/20261214_1751_06/policy_epoch_12000=SS12K \
          camgeom_tacaug/20261213_1837_30/policy_last=TACLAST camgeom_tacaug/20261213_1837_30/policy_epoch_12000=TAC12K \
  --out output/real_eval/sceneshift_1215.csv

# マスクの作成(1 run 約 1 分)。online の split は、--runs で渡した run から作り直されるので、前回の run も含めて渡す
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python src/prepare_online_eval.py --runs output/online/eval_camgeom16k* output/online/eval_tac* output/online/eval_ss* \
  --out dataset/online_eval/v4_rgb

# 右を閉じた位置(rdy:閉じる 5 フレーム前の、はき口と右グリッパーの縦の距離。デモは -9〜-17px)
python output/camgeom_real_1213/rclose.py output/camgeom_real_1213/rclose_1215.csv

# 右腕の射影(閉じた時点。output/online/eval_*normal*cm_* をすべて集計する)
python output/tacaug_real_1214/rproj.py

# ずれの内訳:指令と観測の差、アンサンブル、joint_6 の遅れ(§6.4 と同じ解析)
python output/tacaug_real_1214/ens.py 'output/online/eval_ss*_normal_*cm_*' output/sceneshift_real_1215/ens
python output/tacaug_real_1214/j6lag.py 'output/online/eval_ss*_normal_*cm_*'

# 実機の入力での計画(今回の run の入力を、各モデルにそのまま入れる)
python src/regrasp_reach_eval.py --ckpt $TAC12K $SS16K $SS12K --real 'output/online/eval_ss*_normal_*cm_*' \
  --splits test --grasp_offset dataset/prepro_data/sock_regrasping_dataset_v4_rgb/scene_shift_fit.npz \
  --out output/regrasp_reach/sceneshift_real_1215
```

## 6. 判定の目安

| 項目 | 前回(TAC12K / TACLAST) | 合格の目安 |
|---|---|---|
| 5・7.5cm の両手の把持 | 6/6・6/6 | 悪化しない(5/6 以上) |
| 10・12.5cm の両手の把持 | 3/4・2/3、2/3・2/4 | 同等以上 |
| 遠い位置の右腕の射影(rproj) | 0.77〜0.84 / 0.57〜0.80 | ≥ 0.8 |
| rdy(rclose) | -19〜-24 / -23〜-26px | -20px より下がらない |
| 右で「はき口の近く」を掴んだ割合 | (今回から記録) | 参考 |
| 15cm の左が閉じない回数 | 4/6 | 参考(靴下の置き方の影響が大きい) |

`ens.py` の出力は、次の 2 点を確認する。

- 指令の rdy(`logged_cmd_rdy`)が前回の -14.7 より上がっているか。上がっていれば、計画の改善が実機でも出ている。
- `j6_lag_px`(前回 3.7px)が変わっていないか。

## 7. 結果に応じた次の手

- **右腕は伸びるが、足の下に入る失敗が残る場合**:joint_6 が届かないこと(約 3.5px)が主な原因として残っている。
  - 対処案:joint_6 の指令に、測定した定常の遅れ(約 5°)を足す。剛性は変えず、目標位置だけを補正する。
  - 体の近くで柔らかくしている関節の動きが変わるので、実施するかは別途判断する。
  - 実装済み:`--right-j6-offset-deg`(既定は 0 = 無効)。使い方は §7.1。
- **右腕が伸びなくなった場合**(射影 < 0.6):SS12K を試す(§3 の 4)。それでもだめなら、TAC12K に戻す。
- **15cm の左が閉じない状態が続く場合**:靴下の位置がデモの範囲の外にあるかを `output/tacaug_real_1214/sockshape.py` で確認する。範囲の外なら、置き方を直すのが先。

### 7.1 【使用しない】右の joint_6 の指令補正(`--right-j6-offset-deg`)

冒頭の訂正を参照。補正量 5° の根拠だった「遅れ」は、joint_6 が動いていなかったことによる見かけの値だった。

右の joint_6 の指令にだけ、一定の角度を足す。剛性は変えず、目標位置だけをずらす。

| 項目 | 内容 |
|---|---|
| 対象 | 右の joint_6 のみ。左腕・グリッパー・他の関節は変えない |
| 開始 | 最初の 20 ステップ(2 秒)で 0 から設定値まで徐々に上げる(`--right-j6-offset-ramp`) |
| 解除 | 次のどちらかで、20 ステップかけて 0 に戻し、その run の間は二度と戻さない |
| 解除条件 1 | 右グリッパーの観測した開き幅が 0.035 未満になった(右を閉じた) |
| 解除条件 2 | 右の joint_6 のトルク(平滑化した値)が [0.0, 1.0] の外に出た(接触とみなす)。閉じる前のトルクは、デモで 0.23〜0.80、実機で 0.22〜0.77 |
| 関節の可動範囲 | 補正を足した結果が URDF の範囲を超える場合は、範囲内に収める |
| 記録 | `inference.csv` の `right_arm/joint_6` は補正後の指令。`predicted_14` はモデルの出力のまま。補正量は `right_j6_offset_rad` 列 |

```bash
# まず 2.5° で 10cm を 1 回。ログの解除の表示とトルクを確認してから 5° に上げる
python3 src/rt_control_ACT.py --xela --ckpt_path $SS16K \
--temporal-agg --temporal-agg-steps 1 --temporal-agg-weight 0.01 --control_freq 10 --steps 600 --device 0 \
--right-j6-offset-deg 2.5 \
--save-inputs --execute --output output/online/eval_ss16k_j6off2.5_normal_10cm_01
```

- 補正量の目安:腕がほぼ止まっている時の遅れは 4.6〜5.0°、最後のリーチ中は 7° 前後。まず 5° を上限にする。
- run 名に `j6off<角度>` を入れて、補正なしの run と分ける。
- 右が一度も閉じない run では、トルクで解除されない限り補正が最後まで続く。左の把持に失敗した run は、早めに止める。
- ログの `Right joint_6 offset released at step ...` で、解除の時刻と理由を確認する。

**確認の解析**

```bash
# lag(モデルの出力 − 観測)が 5〜7° から 0〜2° に減るか。トルクがデモの範囲に収まっているか
python output/tacaug_real_1214/j6lag.py 'output/online/eval_*j6off*_normal_*cm_*'
# 実機で閉じた位置(exec_rdy)が、補正なしの -17.9px からどれだけ上がるか
python output/tacaug_real_1214/ens.py 'output/online/eval_*j6off*_normal_*cm_*' output/sceneshift_real_1215/ens_j6off
```

- 期待値:補正 5° で exec_rdy は約 +2.5px(-17.9 → 約 -15)。
- `ens.py` の `logged_cmd_rdy` は `predicted_*` から計算するので、補正を含まないモデルの目標になる。

## 8. 参考

- オフラインの評価:`docs/rgb_aug_progress.md` §7.13、`output/geom_aux/w10_backbone_p03_camgeom_tacaug_sceneshift/`
- 前回の実機の手順と結果:`docs/real_robot_tacaug.md`(§6.4 がアンサンブルと joint_6 の解析)
