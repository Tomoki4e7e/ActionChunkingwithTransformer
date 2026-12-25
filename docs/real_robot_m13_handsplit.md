# 実機実験：腕だけ触覚を見ないモデル（⑬、手分け）

2026-12-23 作成。実機は未実施。オフラインの値は記録した入力・合成場面からの計画で、成功率ではない。

## 0. モデルと確認点

⑬ は ④（OFF16K から幾何の補助損失と注意の誘導を外したもの）と同じ設定・同じシードでゼロから学習し、**腕の出力だけが触覚を見ない**ようにしたもの（`src/modality_split_act.py`）。グリッパーとその他の出力は触覚を含む全入力を見る。パラメータは ④ と同じ形。

オフライン評価（`analysis/modality_gate/out/compare_m13.txt`、1 シード、トルク補正ロールアウト、画像は閉じた瞬間で固定）：

| | ⑬ | ④ | ⑥ |
|---|---:|---:|---:|
| 合成空振りで開く | 38/45 | 45/45 | 21/45 |
| しっかり把持で誤って開く | 1/45 | 1/45 | 1/45 |
| 実機の空振り記録で開く | 25/25 | 24/25 | 14/25 |
| 両手把持中の腕の誤差（未使用デモ、test） | 4.00° | 7.01° | 5.61° |
| 右腕の到達ゲイン（実機の開始状態） | 1.07 | 0.71 | 0.99 |
| 空振り後に後退して近づく（実機記録 25） | 1 | 1 | 1 |

**確認点**

1. 通常の着衣で、右腕が位置に応じて伸び、着衣の成功率が OFF16K を下回らないか（オフラインでは腕の誤差と到達が最良）。
2. 自然に起きた空振りで開くか（オフラインでは ④ よりやや少ない）。開いた後に掴み直せるか（オフラインでは位置を直す動きは出ていない。同じ場所で閉じ直す可能性が高い）。
3. しっかり掴めているのに開く誤動作が出ないか。

空振り後に来た道を戻す処理（評価時だけの RETURN）は入れていない。素の ⑬ だけを試す。

## 1. 制御側の変更（2026-12-23）

- `src/rt_control_ACT_xela.py` に `install_modality_split()` を追加。チェックポイントのフォルダに `modality_split.json` があるときだけ、学習時と同じ手分けを入れる。**オプションでは切り替えない**（⑬ を手分けなしで走らせること、他のモデルに手分けを入れることが起きない）。⑫b（`modality_weight.json`）のチェックポイントは読み込み時にエラーで止める。
- 手分けが入った run は、`run.json` に `"modality_split": "hand"` が記録される。他のモデルの `run.json` は従来と同じ。
- 元のファイルは `analysis/modality_gate/backup/rt_control_ACT_xela.py.orig_20261223`。差分は `diff analysis/modality_gate/backup/rt_control_ACT_xela.py.orig_20261223 src/rt_control_ACT_xela.py`。元に戻すときは、このファイルを `src/rt_control_ACT_xela.py` にコピーする。

オフラインの確認（`analysis/modality_gate/verify_realrobot_m13.py`、記録済みの実機フレーム 30 枚、ROS もロボットも使わない）：

- 制御器の入力経路（リサイズ、空把持パターン除去、正規化）を通した ⑬ の指令と、オフライン評価の ⑬ の指令の差：最大 2.7e-4（rad / m）。
- 制御器の中で触覚だけを別のフレームのものに替えると、腕の指令は完全に同じ（差 0）、グリッパーの指令は変わる。
- ④ と OFF16K は、変更前と変更後の制御器で計画が完全に一致（差 0）。手分けは入らない。
- 変更前の制御器で ⑬ を読むと手分けが入らず、腕の指令が大きく変わる（正規化単位で最大 2.3）。⑬ は必ず変更後の制御器で走らせる。
- 1 回の推論：⑬ 中央値 16 ms（95% 点 27 ms）、④ 15 ms。⑫b の学習で GPU を使っている最中の測定。10 Hz の予算 100 ms に収まる。

## 2. 準備

```bash
cd ~/catkin_ws/src/inoue/ActionChunkingwithTransformer

M13=log/sock_v4/off_nogeom_noattn_handsplit/20261223_0721_38/policy_epoch_16000_seed_0.ckpt
M4=log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt
L=log/sock_v4/rgb_full_aug_d2_geom_w10_backbone_p03_camgeom_tacaug_sceneshift
OFF16K=${L}_empty_both_offset/20261218_2350_54/policy_epoch_16000_seed_0.ckpt

ls $M13 $M4 $OFF16K
cat $(dirname $M13)/modality_split.json            # {"split": "hand", ...} があること
ls $(dirname $M13)/tactile_empty_pattern.npz       # 両手の空把持パターン除去（OFF16K・④と同じファイル）
ls $(dirname $M4)/modality_split.json 2>/dev/null  # 何も出ないこと（④・OFF16K には手分けを入れない）
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
free -g
pgrep -af rt_control     # 前の制御が残っていないこと
pgrep -af imitate_episodes\|modality_weight_act   # ⑫b の学習が動いているか（§6）
```

- XELA のサーバー（`ws://127.0.0.1:5000`、`5001`）を起動しておく。
- 制御の設定は 12/20 の OFF16K（`eval_off16kr2bin_*`）と同じにする：2 値化あり、アンサンブル 0.01、`--gripper-agg-weight 1`、`--gripper-agg-fade 10`、10 Hz。オフライン評価もこの設定（重み 1、弱める時間 10）で行った。
- `--right-miss-reopen` は付けない。
- 靴下の置き方は 12/16・12/20 と同じ。各位置の 1 回目の入力画像（`inputs/000000.png`）を以前の run と見比べる。はき口の高さは `python3 src/check_sock_height.py --pos <位置>`（ロボット用コンテナ内、ロボットには何も送らない）で確かめる。
- ロボット用コンテナへの入り方、ROS と XELA の起動手順は従来どおり（このリポジトリには書かれていない：**要確認**）。

## 3. 最初の動作確認（⑬、1〜2 回）

⑬ を実機の制御で動かすのは初めてである。

1. `--execute` を外して 1 回走らせる（指令を送らない）。端末に `modality split "hand" installed from ...` が出ること、エラーなく最後まで進むこと、`run.json` に `"modality_split": "hand"` と正しい `ckpt_path` があることを確かめる。
2. `--execute` を付け、10cm で 1 回走らせる。人のいない状態で、緊急停止をすぐ押せるようにしておく。腕の動きが ④・OFF16K と比べて極端に速い・大きいことがないか、開いている間にグリッパーが勝手に閉じたり、閉じた直後に開閉を繰り返したりしないかを見る。

```bash
# 1. 指令を送らない確認
python3 src/rt_control_ACT.py --xela --ckpt_path $M13 \
--temporal-agg --temporal-agg-steps 1 --temporal-agg-weight 0.01 --gripper-agg-weight 1 --gripper-agg-fade 10 \
--control_freq 10 --steps 100 --device 0 \
--binary-gripper --save-inputs --output output/online/dry_m13bin_check_10cm_01
cat output/online/dry_m13bin_check_10cm_01/run.json | grep -E 'ckpt_path|modality_split|execute'
```

- 止め方：制御は端末で Ctrl-C で止まる（制御ループの `finally` で後片付けをする）。ロボットを止める緊急停止はロボット側の非常停止を使う。**非常停止の場所と操作、Ctrl-C で止めたときに最後の指令の姿勢で止まるかどうかは、このリポジトリのコードと文書からは確かめられない：要確認**（`docs/AAC_CODEMAP.md`：制御側に独立した非常停止や速度制限は見当たらない）。
- 観測が古くなる（`--max-age` 0.5 s を超える）と、その指令は送られない（制御器の既定の安全策）。

## 4. 実行コマンド

run 名は `eval_<モデル>bin_<試験>_<位置>cm_<番号>`。解析のスクリプトは名前の `_<位置>cm` から位置を読む。

```bash
CKPT=$M13; MODEL=m13r2       # $OFF16K → off16kr2、$M4 → m4r2
TEST=normal                  # 通常の置き方のみ（空振りは自然に起きたものを記録する）
POS=10                       # 5 / 7.5 / 10 / 12.5 / 15
N=01
python3 src/rt_control_ACT.py --xela --ckpt_path $CKPT \
--temporal-agg --temporal-agg-steps 1 --temporal-agg-weight 0.01 --gripper-agg-weight 1 --gripper-agg-fade 10 \
--control_freq 10 --steps 1200 --device 0 \
--binary-gripper --save-inputs --execute --output output/online/eval_${MODEL}bin_${TEST}_${POS}cm_${N}
```

- `--steps 1200`（120 秒）は 12/20 の run と同じ。着衣が早く終わったら Ctrl-C で止めてよい（その旨を記録する）。
- OFF16K の run 名 `off16kr2` は 12/20 にも使っている。番号は既存と重ならないように 21 から始める（`ls output/online | grep off16kr2bin` で確認）。
- 各 run の後、`output/online/<run>/run.json` の `ckpt_path` と（⑬ なら）`modality_split` を確認する。

## 5. 実施順と記録

| 順 | 内容 | モデル | 位置 | 回数 | 目的 |
|---|---|---|---|---|---|
| 0 | 動作確認 | ⑬ | 10cm | 1〜2 | §3 |
| 1 | 通常の着衣 | ⑬ と OFF16K を交互 | 5 位置 | 各モデル 各位置 3 | 確認点 1・3 |
| 2 | 参考 | ④ | 7.5・10・12.5cm | 各 1〜2 | 時間があれば。⑬ との違いは「腕が触覚を見るか」だけ |

- モデルは 1 回ごとに入れ替え、同じ位置・同じ置き方で比べる。位置も 1 回ごとに変える。
- 空振りは作らない。グリッパーが閉じている間に靴下を動かさない（12/23 の解析で、以前のわざと作った空振りの多くは閉じる途中で靴下が動いたものだった）。自然に起きた空振り・浅い把持の run を、確認点 2 として記録する。
- 記録するもの（run ごと、手書きのメモでよい。動画があればなお良い）：
  - 左右それぞれ：最初の把持がしっかり / 浅い / 空振り
  - 空振り・浅い把持の後に開いたか（開いた回数）
  - 開いた後に掴み直せたか（同じ場所で閉じ直したか、位置を変えたか）
  - しっかり掴んでいるのに開いたか（誤って開く）
  - 右腕がはき口まで届いたか（届かない / 行き過ぎ / 届いた）
  - 着衣が最後まで進んだか（成功 / 途中で止まった / 外れた）
  - 止めた理由（最後まで / Ctrl-C / 緊急停止）
- ログ：`output/online/<run>/` に `run.json`、`inference.csv`（観測・指令）、`raw_state.csv`、`inputs/*.png`（`--save-inputs`）が残る。後で `src/real_run_summary.py` などの既存の解析にかけられる。

## 6. ⑫b の学習と同時に走らせてよいか

- ⑫b（腕の出力の重みを学習する版）は 12/23 11:48 から同じ PC の GPU で学習中。学習の終了は 20:00 頃、評価込みで 21:00 頃の見込み。
- 推論時間は学習中でも中央値 16 ms・95% 点 27 ms で、10 Hz の予算（100 ms）に収まる（§1）。
- ただし、学習はデータ読み込みに CPU とメモリを使う（制限 14 GB）。ROS・カメラ・XELA と同時に動かしたときに、観測が遅れて指令が送られないことが起きないかは確かめていない：**要確認**。安全側にするなら、⑫b の学習が終わってから（`analysis/progress_act/out/m12b_arm_weight.done` ができてから）実機を始める。学習中に試す場合は、§3 の指令なしの確認で `inference.csv` の時刻間隔（10 Hz）が保たれているかを先に見る。
