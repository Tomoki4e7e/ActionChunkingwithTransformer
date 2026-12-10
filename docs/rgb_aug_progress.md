# RGB データ拡張:進捗と次の作業(2026-12-10 時点)

`docs/data_aug.md` の要件を満たすため、RGB 画像へのデータ拡張と注意誘導を進めてきた。このファイルは、作業を再開するときの引き継ぎメモである。

## 0. 現状の要約

- 拡張 A・B・C-1・C-2 と注意誘導損失 D-2 を実装し、v4 データで学習・評価まで終えた。一貫性損失 D-1 は未着手。
- **実機評価の候補**:全部入り(A+B+C-1+C-2)を15000エポック学習したモデル。D-2 あり・なしの2つがある(§5.4)。
  - `log/sock_v4/rgb_full_aug_d2_tactile_token/20261210_1345_30/policy_last.ckpt`(D-2 あり)
  - `log/sock_v4/rgb_full_aug_cont_tactile_token/20261210_1345_51/policy_last.ckpt`(D-2 なし)
  - 比較用の基準:`log/sock_v4/rgb_tactile_token/20261209_1830_13/policy_last.ckpt`(拡張なし)
- **わかったこと**:
  1. 拡張を重ねるほど、行動は保護領域(グリッパー+はき口)に依存するようになり、背景・照明の変化に鈍くなる。全部入りが最も強い。
  2. 全部入りを15000エポックまで学習すると、初期動作の精度は拡張なしと同等以上になった。eval の合格率だけ少し低い(87.5% 対 91.4%、11本中0.4本相当)。
  3. D-2 はデコーダの注意の重みを大きく動かすが、精度にも依存度にもほとんど効かない(依存度+5〜12%)。
  4. 注意の重みは、実際に何に依存しているかを正しく表さない。依存は `sensitivity_eval.py` で測る。
  5. オフラインの開ループ評価では、行動は主に状態(関節角・触覚)で決まっていて、画像の寄与は小さい。モデル間の最終的な差は実機でしか判断できない。

## 1. 目的と方針

- 画像エンコーダの注意を、グリッパーが把持している場所・これから把持する場所(靴下のはき口)に向けたい。
  - 靴下や足に固有の目印には頼らない(過学習を避ける)。
  - 人や衣服を扱う他のタスクにも使える汎用的な方法にする。
  - 注意の位置は、各フェーズ(リーチ/把持/着衣)の中で安定させる。
- 入力は RGB 画像に統一した。マスクは学習時の拡張と損失だけに使い、推論時のポリシーは普通の RGB 画像を見る。
  - オンライン制御は `src/rt_control_ACT_xela.py` を使う。RGB のチェックポイントに対応していて、画像の縮小方法(PIL のバイリニア、320x240)も前処理と同じ。
- データセットは `dataset/raw_data/sock_regrasping_dataset_v4`(全140エピソード)。

## 2. 拡張と損失(すべて実装済み、D-1 を除く)

| 段階 | 内容 | 実装 | 学習時のオプション |
|---|---|---|---|
| A | 幾何変換(平行移動・回転・拡大縮小)、色の変換、劣化(ぼかし・ノイズ・JPEG) | `src/rgb_augment.py` | `--rgb_aug` |
| B | マスクを使った領域ごとの色替え(靴下・足・背景)。陰影は残す | `src/mask_augment.py` `augment_regions` | `--mask_aug` |
| C-1 | ランダムな柔らかい影 | `src/rgb_augment.py` `random_shadow` | `--rgb_aug --shadow_aug` |
| C-2 | 保護領域の外での矩形の消去と妨害物体の貼り付け | `src/mask_augment.py` `occlude` | `--occlusion_aug` |
| D-1 | 一貫性損失 | 未着手 | — |
| D-2 | デコーダ1層目のクロスアテンションを保護領域に寄せる損失 | `src/policy.py` `attention_guidance` | `--attn_guide_weight 0.05`(`--attn_guide_goal 0.5`、`--attn_guide_min_cover 0.1`) |

- **適用順**:B → C-2 → A。C-1 は A の中で、幾何変換の後に入る。どれも学習データ(train)だけに適用する。
- **保護領域**:グリッパーを 8px 広げた範囲と、靴下と足が接する帯(はき口)を 8px 広げた範囲。まだ接していない時期は、靴下全体を保護する。C-2 と D-2 で共通に使う。
- **C-2 の強さ**:消去・妨害物体とも確率 0.4、1枚あたり最大2個。最初の設定(0.5、最大3個)では、B・A と重なると画像が壊れすぎた。
- **D-2 の損失**:
  - 画像への注意のうち、保護領域のトークンに入っている割合を share とする。
  - 損失は `relu(log(goal) - log(share))` で、goal を超えたら罰しない。すべてのクエリで平均する。val loss には含めない。
  - 保護領域のマスクは、A の幾何変換と同じ変形をかけて画像と一緒に返す。
  - ログと wandb には `attn_guide`、`attn_target_share`、`attn_target_area` が出る。
- **速度**:全部入りの拡張は 12ms/サンプル。膨張処理を OpenCV に、影のぼかしを 1/4 解像度に変えて、177ms/サンプルから下げた。
- 設定値は dataclass(`RGBAugmentConfig` / `MaskAugmentConfig` / `OcclusionAugmentConfig`)にまとめてあり、`config.yaml` に記録される。

## 3. マスク(完了)

- **靴下・足**:`src/generate_sock_masks.py`(SAM2 カメラ予測器、オンライン推論と同じもの)。全140本がそろっている。
  - 既知の問題:`2026-12-08-09-45-50_sock_7.5cm` のフレーム577に、足マスクの小さな漏れがある。
- **ロボット**:`src/generate_robot_masks.py` とプロンプト `src/prompts/robot_start_pose.json`。全140本がそろっている。
  - 出力:`robot_mask`(腕・グリッパー・胴体・前腕)と `gripper_mask`。
  - グリッパーのプロンプトには、金属の指ブラケットも含めた。把持中は指先パッドが靴下の中に隠れるため。
  - 前腕は途中から画面に入ってくるので、赤いカバーから自動でプロンプトを置き、両方向に追跡する。
  - 既知の問題:
    - 右グリッパーが空のフレームが全体の3.8%ある。主に 12-08 収録分で、グリッパーが画面の外に出ているため。
    - 12-08 の一部には、前腕が抜けるフレームや、グリッパーマスクが腕に漏れるフレームがある。
    - 開始直後の数フレームだけ、右腕に小さな穴がある。
- 手順と注意点は skill `sam2-dataset-masks` にまとめた(`/home/airec/catkin_ws/src/inoue/.claude/skills/sam2-dataset-masks/SKILL.md`)。
- 生成結果:`output/mask_generation_v4/`、`output/robot_masks_v4/`。

## 4. 前処理済みデータセット

- 作成スクリプトは `src/prepare_sock_v4_rgb.py`。出力は `dataset/prepro_data/sock_regrasping_dataset_v4_rgb`。
  - 画像:`camera_right.npy`(RGB、320x240、バイリニア)
  - マスク:`camera_right_{sock,foot,robot,gripper}.packbits.npy`(最近傍で縮小し、幅方向に packbits)
  - その他:`robot_states.npy`、`episode_end.npy`、`episodes.csv`、`dataset.json`
- 分割:train 100本、test 29本、eval 11本。eval は1本の差が約9pt になる。
- `--add-masks NAME...` で、マスクだけを後から追加できる。
- 注意:RGB データのマスクを `*_background.packbits.npy` という名前にしてはいけない。古い輝度拡張が自動で有効になる。

## 5. 学習と結果

- 環境:`env_inoue`。スクリプトは python を直接指定しているので、conda を有効にする必要はない。
- 基本設定:`--policy_class ACT --image_mode rgb --state_dim 216 --separate_tactile_token --chunk_size 50 --batch_size 8 --lr 3e-5 --kl_weight 10`
- 追加したオプション:
  - `--num_workers`(初期値4)
  - `--init_ckpt`:重みから学習を続ける。オプティマイザは作り直す。エポック番号は前回の続きから振られる。
  - 拡張と D-2 のオプションは §2 のとおり。
- 速度:1本だけなら約1.2〜1.4エポック/秒。2本同時でもメモリは足りる(1本約2.8GB)。
- val loss はどの run も約1000エポックで最小になり、その後は上がる。モデルの選択には start_metrics と §6 の評価を使う。

### 5.1 学習スクリプト

| スクリプト | 内容 |
|---|---|
| `train_sock_v4_rgb_aug_ablation.sh` | パターン1〜4を2本ずつ2回に分けて実行(各10000エポック) |
| `train_sock_v4_d2.sh` | A+B の 10k から D-2 で +3000(`ATTN_WEIGHT`、`EPOCHS`、`INIT_CKPT` で変更可) |
| `train_sock_v4_full_d2.sh` | 全部入りの 10k から D-2 で +5000(`ATTN_WEIGHT=0` で D-2 なし、`CKPT_DIR`、`WANDB_NAME`、`ALLOW_PARALLEL=1` で同時実行) |

### 5.2 run の一覧と start_metrics(最後の500エポックの平均)

| run(`log/sock_v4/` 以下) | 拡張 | エポック | test 合格率 | test J4 MAE | eval 合格率 | eval J4 MAE |
|---|---|---|---|---|---|---|
| `rgb_tactile_token/20261209_1830_13` | なし | 5k | 99.3% | 1.10° | 91.4% | 1.44° |
| `rgb_aug_tactile_token/20261209_1728_29` | A | 5k | 83.9% | 1.25° | 79.4% | 1.95° |
| `rgb_aug_tactile_token_cont/20261209_1932_45` | A | 5k+5k | 97.0% | 0.95° | 90.9% | 1.49° |
| `rgb_full_aug_tactile_token/20261210_0040_42` | 全部入り | 10k | 95.8% | 0.94° | 77.9% | 1.49° |
| `rgb_aug_maskaug_tactile_token/20261210_0041_02` | A+B | 10k | 93.3% | 0.77° | 81.8% | 1.14° |
| `rgb_aug_occlusion_tactile_token/20261210_0403_35` | A+C-2 | 10k | 92.5% | 0.86° | 81.0% | 1.49° |
| `rgb_aug_shadow_tactile_token/20261210_0403_52` | A+C-1 | 10k | 98.7% | 0.78° | 86.2% | 1.35° |
| `rgb_aug_maskaug_d2_tactile_token/20261210_1236_28` | A+B+D-2 | 10k+3k | 97.0% | 0.75° | 82.0% | 1.06° |
| **`rgb_full_aug_cont_tactile_token/20261210_1345_51`** | 全部入り | 10k+5k | **99.9%** | **0.70°** | **87.5%** | 1.07° |
| **`rgb_full_aug_d2_tactile_token/20261210_1345_30`** | 全部入り+D-2 | 10k+5k | 99.4% | 0.76° | 85.1% | **1.04°** |

- `rgb_aug_tactile_token/20261209_1726_26` は100エポックで止まった試し実行なので、無視してよい。
- 拡張が強いほど収束は遅い。全部入りは10000エポックではまだ伸びていて、15000エポックで拡張なしと同等以上になった。
- 全部入りの続きの2本は、最後の1000エポックでも eval 合格率が +2pt 前後伸びていた。ただ、伸びは小さくなっている。
- **D-2 のあり・なし**(同じ +5000エポック):test 99.4% 対 99.9%、eval 85.1% 対 87.5%、J4 はほぼ同じ。D-2 による精度の差はない。A+B+D-2 で見えた改善も、学習を延ばした効果と考えられる。

### 5.3 D-2 の挙動

- 学習中の share は、10エポック以内に約0.58で頭打ちになる(goal は0.5)。
- 生のデコーダ注意(`attention_eval.py --heat decoder`、test)での interaction への注意の割合と lift:
  - 拡張なし:0.005 / 0.09
  - 全部入り(15k):0.19 / 2.9。C-2 だけで、注意はある程度寄る。
  - 全部入り+D-2(15k):0.32 / 4.9
- rollout(エンコーダでの混ざりも考慮した推定)の interaction_lift は 0.65〜0.89 にとどまる。D-2 で動くのは、デコーダがどの位置のトークンを読むかであって、そのトークンが持つ情報の出どころではない。

### 5.4 依存度(`sensitivity_eval.py`、`--fill swap`、test。eval も同じ傾向)

| モデル | selectivity | 保護領域を変えたとき | 背景の色替え | 明るさ・色 | 画像全体を差し替え |
|---|---|---|---|---|---|
| 拡張なし | 3.0 | 0.85° | 0.93° | 0.36° | 1.97° |
| A(10k) | 3.9 | 0.49° | 0.21° | 0.05° | 0.99° |
| A+B | 5.6 | 0.37° | 0.07° | 0.03° | 0.84° |
| A+B+D-2 | 6.1 | 0.40° | 0.07° | 0.03° | 0.87° |
| 全部入り(10k) | 13.5 | 0.39° | 0.06° | 0.03° | 0.68° |
| 全部入り(15k) | 13.6 | 0.36° | 0.05° | 0.02° | 0.64° |
| 全部入り+D-2(15k) | **14.3** | 0.35° | 0.05° | 0.02° | 0.63° |

- 値は予測した行動の変化量(先頭10ステップ、腕14関節の平均、度)。selectivity は「保護領域を変えたときの変化量 ÷ 同じ形を別の場所で変えたときの変化量」。
- 把持フェーズの selectivity は、全部入り(15k)が 19.7、+D-2 が 21.3。eval では 43 と 38 だった。
- `--fill blur` では、全部入り系の selectivity は 26〜30 になる。C-2 の消去と似た埋め方なので有利になり、公平な比較には使わない。
- 画像全体を別エピソードのものに差し替えても、記録された動作との誤差は 0.0〜0.25° しか増えない(元の誤差は約4°)。オフラインでは、画像の寄与が小さい。
- 結果:`output/sensitivity_eval/`(`full_cont_{test,eval}_swap`、`full_cont_test_blur`、`test_swap`、`test_blur` など)。

## 6. 評価ツール

| ツール | 測るもの | 主なオプション |
|---|---|---|
| `src/attention_eval.py` | デコーダ1層目の注意(rollout または生の値)の、領域ごとの割合と lift、重心のばらつき、フェーズ別の集計 | `--heat rollout\|decoder`、`--queries 5`、`--stride` |
| `src/sensitivity_eval.py` | 画像の一部を変えたときの行動の変化量(protected / control / garment / body / gripper / background / color / whole)と selectivity | `--fill blur\|mean\|swap`、`--horizon 10`、`--controls 3` |

```bash
python src/sensitivity_eval.py --fill swap --ckpt <A.ckpt> <B.ckpt> \
  --dataset_dir dataset/prepro_data/sock_regrasping_dataset_v4_rgb --split test --stride 5 --out output/sensitivity_eval/<名前>
python src/attention_eval.py --heat decoder --ckpt <A.ckpt> <B.ckpt> \
  --dataset_dir dataset/prepro_data/sock_regrasping_dataset_v4_rgb --split test --stride 5 --out output/attention_eval/<名前>
```

### 実機データ(`output/online`)の評価

- `src/prepare_online_eval.py` は、実機の run を評価ツール用のデータに変換する。
  - 入力:`inference.csv` と `inputs/*.png`。制御時に `--save-inputs` を付けた run だけが使える。
  - 出力:前処理済みデータと同じ形式の split(既定名 `online`)。
  - マスク:学習時と同じ SAM2 の方法で、靴下・足・ロボット・グリッパーを作る。
  - 確認用:`sheets/<run>.jpg` に重ね描き画像を出す。
  - 将来の参照:記録された実際の関節軌道。
- 前腕を腕につなぐ距離 `FOREARM_REACH` は121にしてある。320x240 から拡大した画像では、学習時の31だと前腕の大半が落ちたため。
- `rt_control_ACT_xela.py` は、各 run に `run.json`(チェックポイント、オプション)を書くようにした。`episodes.csv` の `ckpt` 列に反映される。
- 速度:1 run(400ステップ)あたり約1分。

```bash
python src/prepare_online_eval.py --runs output/online/eval_* --out dataset/online_eval/v4_rgb
python src/sensitivity_eval.py --fill swap --ckpt <A.ckpt> <B.ckpt> --dataset_dir dataset/online_eval/v4_rgb --split online --stride 5 --out output/sensitivity_eval/online
```

- 確認として、旧モデルの 12-07 の run 2本で動かした。拡張なしの selectivity は5.8、全部入り+D-2 は52.9だった。

- 注意の重み(特に rollout)は、実際の依存を表さない。拡張なしのモデルは、注意の lift が1未満でも、依存の selectivity は3あった。
- フェーズはグリッパーの開き(25mm 未満で閉)から決める:reach / grasp(閉じ始め±3フレーム) / manipulate / release。
- `sensitivity_eval` は、フレームごとに乱数を固定しているので、どのモデルも同じ入力で比べられる。

## 7. 次の作業(推奨順)

1. **実機評価**:拡張なしと、全部入り15kのモデル(D-2 あり。余裕があれば D-2 なしも)を比べる。`src/rt_control_ACT_xela.py` を使う。
   - 通常の条件
   - 照明・背景の布・机の上の余計な物を変えた条件(拡張の狙い)
   - 靴下の位置・長さを変えた条件(画像を見ないと対応できない場面)。拡張ありのモデルは画像全体への依存が小さいので、ここで弱くならないかを確認する。
2. **実機データの評価**:実機の run を `prepare_online_eval.py` で変換し、`attention_eval` と `sensitivity_eval` にかける(§6)。
3. 実機の結果しだいで、次のどちらかを行う。
   - 頑健さが足りない場合:C-2 を強める、または D-1(一貫性損失)を実装する。
   - 画像を使わず失敗する場合:拡張を弱める、または画像への依存を促す工夫(状態入力のドロップアウトなど)を検討する。
4. D-2 を続けるなら、損失を rollout にかける版を試す。今の版は精度・依存度への効果が小さいので、優先度は低い。

## 8. 主なファイル

| ファイル | 役割 |
|---|---|
| `src/rgb_augment.py` | A と C-1。マスクの同時変形(`extra`) |
| `src/mask_augment.py` | B と C-2、保護領域 `protected_region` |
| `src/utils.py` | `EpisodicDataset`(マスクの読み込み、拡張、D-2 のターゲット)、`load_data` |
| `src/policy.py` | `ACTPolicy`(D-2 の損失) |
| `src/imitate_episodes.py` | 学習。拡張・D-2・`--init_ckpt`・`--num_workers` |
| `src/generate_sock_masks.py`、`src/generate_robot_masks.py`、`src/prompts/robot_start_pose.json` | マスクの生成 |
| `src/prepare_sock_v4_rgb.py` | v4 の RGB 前処理と、マスクの追加 |
| `src/attention_eval.py`、`src/sensitivity_eval.py` | 評価ツール |
| `src/prepare_online_eval.py` | 実機の run を評価用データに変換 |
| `train_sock_v4_*.sh` | 学習スクリプト(§5.1) |
| `tests/test_{rgb,mask,occlusion}_augment.py`、`tests/test_attention_guidance.py`、`tests/test_sensitivity_eval.py` | テスト(全体で44件、`test_prepare_online_eval.py` を含む。`CUDA_VISIBLE_DEVICES= python -m pytest -q tests`) |
