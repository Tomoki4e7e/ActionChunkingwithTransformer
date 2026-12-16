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

## 9. 実機の結果(12-15、31 run)と左の空振りの解析

**データの注意**

- `eval_tac12k_joint_fix_*` の 15 run は、名前と違い、すべて SS16K で走っていた(`run.json` と、出力の再現の両方で確認)。**修正後のコードでの TAC12K のデータはまだない**。以下では SS16K の 2 回目のセットとして扱う。
- `eval_tac12k_normal_5cm_01/run.json` は、12-15 12:52 の起動で上書きされた(SS16K と書かれている)。中の `inference.csv` は 12-14 の TAC12K のもの。
- 13:42 のマスク作成はメモリ不足で強制終了し、マスクは全 run で空だった。13:42〜13:43 に出した `rclose_1215.csv`、`ens.py`、`rdy_plan` の実機の値は無効。`src/prepare_online_eval.py` は 1 run ずつ読むように直した。

> **訂正(12-15 夕方)**:下の表と「12/13・1/18」は、指同士が当たっただけの空振りも成功に数えており、誤り。正しい値は §11。

**右の触覚が 10 秒以上続いた run(両手で持てた目安)**

| | 5cm | 7.5cm | 10cm | 12.5cm | 15cm | 計 |
|---|---|---|---|---|---|---|
| SS16K 1 回目 | 0/3 | 2/3 | 1/4 | 2/3 | 1/3 | 6/16 |
| SS16K 2 回目(名前は tac12k_joint_fix) | 0/3 | 2/3 | 2/3 | 3/3 | 3/3 | 10/15 |
| 参考:TAC12K(12-14、joint_6 固定) | 3/3 | 3/3 | 2/3 | 1/3 | 0/3 | 9/15 |

**左の空振り**

- 右が最初に閉じる直前に左の触覚が強い(> 8,000)run では、右の最初の把持は 12/13 成功。弱い run では 1/18。
- 弱い run の触覚(約 4,400)は互いに相関 0.98、把持できた run とは 0.26。生地なしで指どうしが当たったパターン。
- この触覚を入れると、CAM16K・TAC12K・SS16K とも右を閉じる計画を出す(0.87〜1.00)。空振りを把持とみなしている。
- **閉じる動作が遅い**:開き幅 45→10mm にかかるステップは、デモ 3、チャンク内の計画 7、実機の指令 32。アンサンブルが、時刻の少しずつ違う計画を平均するため。縁に当たる時点の開き幅は、デモ 50mm、実機 約 31mm。
  - 45→25mm のステップ数(中央値):把持できた run 11、空振り 20(p=0.03、31 run、多重比較の補正なし)。
- **縁への掛かりが浅い**:下側の指は、把持できた run で縁の 28px 下、空振りで 24px 下(p=0.01、同上)。12-14 の TAC12K は 30〜35px 下で、joint_6 の固定により低めに入っていた。
- 原因ではなかったもの:手首の向き(デモとの差 約 6°)、指令への追従(閉じる時点の差 1〜2px)、SS16K と TAC12K の計画の差(同じ入力で 1〜2px)。
- 12-14 のアンサンブルの解析は、位置だけを見ていて、開閉の速さを見落としていた。

**対策案(12-15 に実装。使い方は §10)**:グリッパーの指令だけを 2 値化する。アンサンブル後の開き幅が 25mm を下回るまで全開、下回ったら全閉(開く側はヒステリシス)。デモの開き幅も 98.6% のフレームで 5〜45mm の外にある。観測の開き幅を全開に置き換えても、閉じる時刻は変わらない(31/31 run、中央値 0、p10 −1 ステップ)。

スクリプトと図:`output/sceneshift_real_1215/left_miss/`

## 10. グリッパー指令の 2 値化(`--binary-gripper`)とアンサンブルの重み

既定は無効。実機の結果は §11。

- 予測した開き幅が 25mm を下回るまで全開(50mm)、下回ったら全閉(0mm)。35mm を超えたら開き直す。左右は独立。
- 全閉までは 3 ステップ(デモと同じ 0.3 秒)。腕の関節の指令は変えない。
- `predicted_7`・`predicted_16` はモデルの出力のまま。`left_gripper/finger_joint`・`right_gripper/finger_joint` が実際の指令。
- 変更用のオプション:`--binary-gripper-close-below`、`--binary-gripper-open-above`、`--binary-gripper-steps`。
- マスク入力の制御器では使えない。
- 既に run がある `--output` を指定すると、`run.json` を書く前に止まる。

```bash
L=log/sock_v4/rgb_full_aug_d2_geom_w10_backbone_p03_camgeom_tacaug
SS16K=${L}_sceneshift/20261214_1751_06/policy_epoch_16000_seed_0.ckpt
POS=5; N=01          # 5 と 10cm を各 3 回。2 値化あり・なしを交互に行う
python3 src/rt_control_ACT.py --xela --ckpt_path $SS16K \
--temporal-agg --temporal-agg-steps 1 --temporal-agg-weight 0.01 --control_freq 10 --steps 600 --device 0 \
--binary-gripper --save-inputs --execute --output output/online/eval_ss16kbin_normal_${POS}cm_${N}
# 比較用(なし):--binary-gripper を外し、run 名を eval_ss16knobin_normal_${POS}cm_${N} にする
```

**アンサンブルの重み k(オフライン、SS16K、左グリッパー)**

| k | 45→25mm のステップ(実機入力) | 閉じる時刻の誤差(デモ test、平均の絶対値) | 左が閉じた回数 / run(実機入力、2 値化あり。左の把持が成立 / 空振り) | 腕の指令の細かな揺れ(度) |
|---|---|---|---|---|
| 0.01(現在) | 15 | 6.2 | 1.8 / 1.2 | 0.10 |
| -0.05 | 13 | 3.4 | 2.0 / 2.2 | 0.13 |
| -0.1 | 8 | 1.8 | 2.4 / 4.8 | 0.21 |
| -0.3 | 5 | 1.6 | 2.9 / 5.6 | 0.51 |
| 最新のみ | 4 | 1.8 | 3.5 / 6.4 | 2.24 |

- 2 値化すると、どの k でも 45→25mm は 2 ステップになる。デモは 2。
- 右の閉じる時刻の誤差は、k=0.01 で 14.9、-0.05 で 3.1、-0.1 で 2.0 ステップ。
- k を負にすると、空振りの後に開き直すのが早くなる。一方、把持中に開く回数も少し増える。
- 記録した入力を流しただけの値なので、実機の動きが変わった後のことは分からない。
- 順番:まず 2 値化だけを試す。次に 2 値化 + `--temporal-agg-weight -0.05`、問題がなければ -0.1。

解析:`output/sceneshift_real_1215/left_miss/weights.py`

## 11. 2 値化あり・なしの実機結果(12-15 16:29〜17:00)と成功判定の訂正

12 run すべて SS16K、k=0.01。違いは 2 値化だけ。ただし交互ではなく、5cm あり → なし、10cm あり → なし の順に実施。

**成功判定の訂正**:指同士が当たると、触覚はほぼ同じ値(右 約 8,700、左 約 4,400)・同じパターン(相関 1.00)になる。従来の「右の触覚が 10 秒持続」はこれも成功に数えていた。
以後は「強さ > 2,000 かつ 指同士のパターンとの cos < 0.85」が 10 秒続いた run を成功とする。最終画像とも一致した。

| | 5cm | 10cm | 計 | 旧判定 |
|---|---|---|---|---|
| 2 値化あり | 0/3 | 3/3 | 3/6 | 6/6 |
| 2 値化なし | 1/3 | 3/3 | 4/6 | 4/6 |

追加の run(2 値化あり、靴下が斜め):左 10cm・右 5cm は 1/3、左 5cm・右 10cm は 0/3。

**過去の値の訂正**:SS16K 1 回目 6/16 → 2/16、2 回目 10/15 → 4/15、TAC12K(joint_6 固定)9/15 → 0/15。
右の最初の把持(SS16K、§11 の 12 run を含む):左が本当に持てた run で 10/23、そうでない run で 1/20。

- 2 値化で閉じる速さは 2〜3 ステップになった(なしは 8〜34)。
- 左の最初の把持は、あり 5/6、なし 4/6。差があるとは言えない。
- 右が空振りしたとき、2 値化なしは幅 6〜12mm で止まり、約 5 秒後に開いてやり直した。2 値化ありは全閉し、指同士の接触のまま進み、一度もやり直さなかった(5cm の 3/3)。
- 指同士の触覚を「接触なし」に置き換えてもモデルは開かない(オフライン、開く時刻の差は多くが 0〜10 ステップ)。触覚の置き換えだけでは足りない。
- 空振り後に閉じ直すデモ(右)は train 1/100、test 8/29、eval 1/11。学習データにやり直しの例がほとんどない。
- 右の指先が靴下の端より内側に入る量(中央値):5cm は実機 -1px、デモ 6px(p=0.006)。7.5cm は 0 と 4.5px(p=0.03)。ただし左が持てた run の中では、この量で右の成否は分かれなかった。

解析:`output/binary_gripper_real_1215/`(rescore.py, right_true.py, retry_demo.py, selfcontact.py, extra.py, stats.py)

## 12. 右の空振り後に強制的に開く(`--right-miss-reopen`)

既定は無効。実機では未検証。

**背景**:SS16K は、右の指が閉じ切ると触覚に関係なく着衣に進む。右の触覚を「接触なし」に差し替えても、開き直す計画は 0%(CAM16K は 96%、tacaug だけのモデルは 0%)。触覚の入力を書き換えても効かないので、指令を上書きする。

- 検出:右の開き幅が 5mm 未満で、触覚が指同士の接触パターン(`src/right_finger_contact.json`)と cos 0.9 以上、強さ 3,000 超。これが 5 ステップ続いたら空振りとする。見るのは閉じてから 20 ステップまで。
- 動作:右グリッパーを 3 ステップで全開にする。10 ステップ以上保ち、モデルの予測幅が 35mm を超えたら制御を返す。超えなくても 50 ステップで返す。1 run に最大 3 回。
- 腕の指令は変えない。開いている間も、両腕はモデルの指令どおりに動く(右腕を戻すには下の `--right-miss-return-arm`)。
- 基線は、run の最初に右が開いている 20 ステップの平均。この間に右で何かに触れないこと。
- `--execute` のときだけ働く。`inference.csv` に `right_miss_cos` と `right_miss_hold`(1 = 強制的に開いている、2 = さらに右腕が戻り終えて待っている)を追加する。`predicted_*` はモデルの出力のまま。
- マスク入力の制御器では使えない。

**記録での確認**(12-15 の SS16K の run、window 30):2 値化ありの空振りは 11/11 を閉じてから 0.7 秒で検出し、把持成立 11 回の誤検出は 0。2 値化なしは指同士の接触 14/14(中央値 1.6 秒、最大 2.0 秒)。把持成立に分類された回での反応は、デモ 3/149、2 値化なし 2/20 で、すべて 2.2 秒以降だったため window を 20 にした。

**限界**
- 指が閉じ切らずに止まる空振り(2 値化なしに多い)は対象外。
- 開いた状態を入力しても、SS16K の腕は着衣方向に進む計画のまま(オフライン)。開くだけでは掴む位置に戻らず、ずれた位置で閉じ直す可能性がある。
- パターンは 12-15 の 1 run から作った。触覚センサを付け直したら作り直す。

```bash
POS=5; N=01          # SS16K は §10 と同じ
python3 src/rt_control_ACT.py --xela --ckpt_path $SS16K \
--temporal-agg --temporal-agg-steps 1 --temporal-agg-weight 0.01 --control_freq 10 --steps 600 --device 0 \
--binary-gripper --right-miss-reopen --save-inputs --execute --output output/online/eval_ss16kbin_reopen_normal_${POS}cm_${N}
```

**右腕を戻す(`--right-miss-return-arm`)**:`--right-miss-reopen` と併用する。既定は無効。実機では未検証。

1. 右グリッパーの開き幅の実測が 35mm 以上になるまで、右腕はその場で待つ。開かなければ動かない。
2. 閉じ始めてからの右腕の指令を逆順にたどり、閉じる直前(実測の幅が 35mm 以上だった最後のステップ)の姿勢に戻る。
3. 戻ったらモデルの古い予測(アンサンブル)を消し、予測し直す。予測幅が 35mm を超えたら(または開いてから 50 ステップで)右腕とグリッパーをモデルに返す。
4. 指令の切り替わりは 20 ステップかけてつなぐ(左腕は予測を消したとき、右腕は返したとき)。

記録での確認(2 値化ありの空振り 11 回、`ret.py`):

- 検出時の右腕は、閉じる直前から 1.2〜3.3 度。戻る経路は 8〜9 ステップ。
- 戻った状態と閉じる直前の画像を入れると、モデルは開いたまま始めて 4〜14 ステップ後に閉じ直す計画を出す。
- 左腕は止めない。検出時は 1〜4 度の移動だが、その 20 ステップ後には 9〜17 度(戻す処理なしの記録)。着衣が進んだ画像を入れると、すぐ閉じる計画が増える。

- SS16K での簡易な模擬(`sim_return.py`、空振り 11 回):左腕と画像が記録どおり進む場合、戻った直後にモデルが制御を受け取るのは 5/11。残り 6/11 は 50 ステップの時間切れで返り、すぐ閉じる。左腕と画像も閉じる直前の状態なら 11/11 がすぐ受け取り、閉じるのは検出の 18〜42 ステップ後。画像は記録の流用なので目安。
- 模擬での腕の指令は 1 ステップ最大 1.3 度(デモの 99 パーセンタイルは 4.0 度)。

**左腕も戻す(`--right-miss-return-left`)**:`--right-miss-return-arm` と併用する。既定は無効。実機では未検証。

- 空振りを検出したら左腕も止める。右グリッパーが開いたら、両腕が同時に指令を逆順にたどり、右が閉じる直前の姿勢に戻って待つ。
- 左グリッパーの指令は、検出時の値のまま保つ(靴下を離さないため)。左が本当に掴めているかは確認しない。
- 両腕と左グリッパーは、右と同時にモデルへ返す。返した後の左腕は止めない。
- SS16K での模擬(`sim_return_left_diag.py`、空振り 11 回、両腕とも指令に追従):戻った直後にモデルが制御を受け取るのは 11/11。ただし右の指が閉じた後の画像を使うと 5/11 に下がるので、画像の見え方に左右される。戻した後の靴下のたるみは模擬できていない。

```bash
--binary-gripper --right-miss-reopen --right-miss-return-arm --right-miss-return-left
```

戻るのは空振りしたときの位置なので、掴む位置のずれ自体は直らない。

解析:`output/right_miss_1215/`(swap.py, swap2.py, detect.py, opened.py, ret.py, replay_option.py)
