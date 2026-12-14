# ACT: Action Chunking with Transformers

靴下再把持の `sock_v4` モデル、前処理済みデータ、実機記録と評価結果の保存・復元は [Hugging Face の手順](docs/huggingface.md) を参照してください。

### *New*: [ACT tuning tips](https://docs.google.com/document/d/1FVIZfoALXg_ZkYKaYVh-qOlaXveq5CtvJHXkY25eYhs/edit?usp=sharing)
TL;DR: if your ACT policy is jerky or pauses in the middle of an episode, just train for longer! Success rate and smoothness can improve way after loss plateaus.

#### Project Website: https://tonyzhaozh.github.io/aloha/

This repo contains the implementation of ACT, together with 2 simulated environments:
Transfer Cube and Bimanual Insertion. You can train and evaluate ACT in sim or real.
For real, you would also need to install [ALOHA](https://github.com/tonyzhaozh/aloha).

### Updates:
You can find all scripted/human demo for simulated environments [here](https://drive.google.com/drive/folders/1gPR03v05S1xiInoVJn7G7VJ9pDCnxq9O?usp=share_link).


### Repo Structure
- ``imitate_episodes.py`` Train and Evaluate ACT
- ``policy.py`` An adaptor for ACT policy
- ``detr`` Model definitions of ACT, modified from DETR
- ``sim_env.py`` Mujoco + DM_Control environments with joint space control
- ``ee_sim_env.py`` Mujoco + DM_Control environments with EE space control
- ``scripted_policy.py`` Scripted policies for sim environments
- ``constants.py`` Constants shared across files
- ``utils.py`` Utils such as data loading and helper functions
- ``visualize_episodes.py`` Save videos from a .hdf5 dataset


### Installation
Ubuntu 20.04 CUDA version 12.5

    conda create -n .act python=3.10
    conda activate .act
    pip install "numpy<2"
    pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2
    conda install -c conda-forge pyquaternion pyyaml rospkg pexpect opencv matplotlib einops packaging h5py ipython
    cd act/detr && pip install -e .

### Train

このマシンでは、学習を実行するターミナルで既存のConda環境 `env_inoue` を有効にします。Installationの手順で新規に環境を作成した場合は、`conda activate .act` を使ってください。

```bash
cd ActionChunkingwithTransformer
conda activate env_inoue

python3 src/imitate_episodes.py \
  --dataset_dir './dataset/prepro_data/data_temp' \
  --episode_len 199 \
  --state_dim 36 \
  --ckpt_dir ./log \
  --seed 0 \
  --temporal_agg \
  --device 0
```

**パラメータ説明:**
- `episode_len`: 1エピソードのステップ数（data_check.ipynbで確認）
- `state_dim`: ロボット状態の次元数（angle:14 + torque:14 + tactile:8 = 36）
- `temporal_agg`: temporal ensemblingを有効化（推奨）
- `device`: GPU番号（CPUの場合は -1）

### 靴下マスクを使ったACTの比較

学習時の `--image_mode` で画像入力を指定します。

| 値 | 画像入力 | 使用するデータセット |
|---|---|---|
| `rgb`（既定） | 元のRGB | RGB版 |
| `sock_only` | 靴下マスク | 合成画像版 |
| `sock_foot` | 靴下マスク・足マスク | 合成画像版 |
| `sock_foot_luma` | 靴下マスク・足マスク・輝度 | 合成画像版 |
| `sock_foot_depth_luma` | 靴下の相対深度・足の相対深度・輝度 | 深度マスク版 |

合成画像版は `notebook/data_check_mask_luma.ipynb` で生成します。例えば、靴下マスクだけで学習するコマンドは次の通りです。

```bash
python3 src/imitate_episodes.py \
  --dataset_dir ./dataset/prepro_data/sock_regrasping_dataset_v1_mask_luma \
  --ckpt_dir ./log/sock_only --image_mode sock_only --state_dim 216 \
  --chunk_size 50 --batch_size 8 --lr 3e-5 --num_epochs 1000 --seed 0 --device 0
```

二値マスクは入力時に0/1となり、使用しないチャネルはゼロになります。輝度を使用する条件では、trainの実フレームから求めた平均と標準偏差で輝度を標準化します。各条件は個別に学習し、オフライン評価の `src/test.py` はチェックポイント付属の `config.yaml` から入力設定を復元します。

深度マスク版は `notebook/data_check_depth_mask_luma.ipynb` を上から実行して生成します。同一フレームの `depth_mask/sock_depth` と `depth_mask/foot_depth` の画素値を保ち、学習時に255で割ります。リポジトリ直下で次を実行すると、生成した `dataset/prepro_data/sock_regrasping_dataset_v1_depth_mask_luma` を使って学習し、結果を `log/sock_foot_depth_luma` に保存します。

```bash
python3 src/train_sock_depth_luma.py --device 0
```

この学習コマンドの既定は状態216次元、予測長50、バッチサイズ8、学習率 `3e-5`、1,000エポック、seed 0です。`--wandb` などは通常のACT学習と同じ引数を指定できます。

### v2の背景をランダム化して学習する

`sock_regrasping_dataset_v2_background_aug` は、元のグレースケール画像とフレームごとの拡張範囲を保存しています。SAM 2で追跡した両腕・グリッパと既存の足・靴下マスクを保護し、木床の色に該当する領域の境界からさらに4画素を除いています。学習時はサンプルを読み込むたびに50%の確率で、その範囲の輝度にランダムな明暗の模様と細かなノイズを混ぜます。test・evalでは元の画像を使います。

```bash
conda activate env_inoue
python3 src/imitate_episodes.py \
  --dataset_dir ./dataset/prepro_data/sock_regrasping_dataset_v2_background_aug \
  --ckpt_dir ./log/sock_v2_background_aug --image_mode sock_foot_luma --state_dim 216 \
  --chunk_size 50 --batch_size 8 --lr 3e-5 --num_epochs 1000 --seed 0 --device 0
```

靴下・足・両腕・グリッパーのマスク外全体を拡張する場合は次のコマンドを使います。全背景版は各フレームでこれらのマスクの和集合を反転するため、機体の胴体や床にある物も拡張対象です。適用確率とノイズの設定は木床版と共通です。

```bash
python3 src/imitate_episodes.py \
  --dataset_dir ./dataset/prepro_data/sock_regrasping_dataset_v2_full_background_aug \
  --ckpt_dir ./log/sock_v2_full_background_aug --image_mode sock_foot_luma --state_dim 216 \
  --chunk_size 50 --batch_size 8 --lr 3e-5 --num_epochs 1000 --seed 0 --device 0
```

全背景の見え方をより大きく変えるには、学習時に `--strong_background_aug` を追加します。適用確率は50%から90%、適用時にランダム模様が占める割合は30–70%から85–100%、画素単位のガウスノイズの標準偏差は0.04から0.10になります（輝度は0–1）。変更対象は保存済みの背景マスク内の輝度です。靴下と足の深度チャネルおよび保護領域の輝度は元の観測を使います。

深度マスク・強い全背景拡張・触覚分離を組み合わせる例です。

```bash
WANDB_MODE=offline MPLBACKEND=Agg python3 src/imitate_episodes.py \
  --dataset_dir ./dataset/prepro_data/sock_regrasping_dataset_v2_depth_mask_luma_full_background_aug \
  --ckpt_dir ./log/sock_v2_updated_split/depth_mask_luma_full_background_aug_tactile_token_strong_bg \
  --image_mode sock_foot_depth_luma --state_dim 216 --separate_tactile_token --strong_background_aug \
  --chunk_size 50 --batch_size 8 --lr 3e-5 --num_epochs 1000 --seed 0 --device 0 --wandb
```

### W&Bで学習履歴を記録する

学習環境で初回に `python -m pip install wandb` と `wandb login` を実行し、学習コマンドに `--wandb` を追加します。次の例は予測長50の学習を `sock-regrasping` プロジェクトに記録します。

```bash
WANDB_PROJECT=sock-regrasping WANDB_NAME=act-chunk50-seed0 \
python3 src/imitate_episodes.py \
  --dataset_dir ./dataset/prepro_data/sock_regrasping_dataset_v1 \
  --ckpt_dir ./log/sock_regrasping --state_dim 216 \
  --chunk_size 50 --batch_size 8 --lr 3e-5 --num_epochs 1000 --seed 0 \
  --device 0 --wandb
```

各エポックの学習・検証指標（ACTでは `loss`、`l1`、`kl`）と学習設定を記録します。`best_epoch` と `best_val_loss` は `policy_best.ckpt` の選択に使った値です。`WANDB_PROJECT` を省略するとプロジェクト名は `act`、`WANDB_NAME` を省略すると実行名はチェックポイントの日時フォルダ名になります。

オフラインで記録する場合は、ログインを省略し、上のコマンドに環境変数 `WANDB_MODE=offline` を追加します。ログはチェックポイントと同じ日時フォルダの `wandb/offline-run-*` に保存されます。後から同期するには `wandb login` の後で `wandb sync <offline-runのパス>` を実行します。

### 触覚を独立したトークンとして扱うACT

学習時に `--separate_tactile_token` を指定すると、現在の観測を「関節角度＋外部トルク」と「触覚」の2トークンに分けます。216次元のXELAデータでは先頭36値（角度18＋トルク18）と残り180値、36次元データでは先頭28値（角度14＋トルク14）と残り8値をそれぞれ射影します。学習時の潜在変数エンコーダと、学習・推論で共通の画像特徴を扱うTransformerの両方に適用します。各時刻の予測対象は従来どおり全状態です。

直近の全背景拡張モデルと同じデータ・学習条件で比較するには、リポジトリ直下で次を実行します。

```bash
python3 src/imitate_episodes.py \
  --dataset_dir ./dataset/prepro_data/sock_regrasping_dataset_v2_full_background_aug \
  --ckpt_dir ./log/sock_v2_full_background_aug_tactile_token \
  --policy_class ACT --state_dim 216 --image_mode sock_foot_luma --separate_tactile_token \
  --chunk_size 50 --batch_size 8 --lr 3e-5 --num_epochs 1000 --seed 0 --device 0
```

学習時にフラグを省略すると従来の1トークン方式になります。オフライン検証と実機推論はチェックポイントに付属する `config.yaml` から方式を復元し、この設定項目がない既存チェックポイントにも対応します。上のモデルをXELA実機で推論・記録する例です。`<学習日時>` は学習で作成されたディレクトリ名に置き換えてください。

```bash
python3 src/rt_control_ACT_xela_mask.py \
  --ckpt_path "log/sock_v2_full_background_aug_tactile_token/<学習日時>/policy_best.ckpt" \
  --device 0 --adoption_length 5 --control_freq 10
```

### 靴下ACTの開始姿勢に関する評価

216次元の靴下ACTの学習に `--start_metric_splits train eval` を追加すると、各エポックの重み更新後に指定splitの全試行を評価し、チェックポイントのディレクトリに `start_metrics.csv` を保存します。`--wandb` 使用時は同じ値を `start_metrics/` にも記録します。

- `first5_left_j4_mae_deg` は各試行の先頭5観測から毎回新しく予測した最初の左J4目標と、次の教示フレームとの差の絶対値を度で集計します。次フレームが存在する観測だけを使い、試行ごとの平均を均等に平均します。
- `initial_arm14_pass_pct` は初回目標と初回実測の差が腕14関節すべてで5°以内だった試行の割合（%）です。`passed_episodes` と `episodes` が分子・分母です。

### Test (Offline Evaluation)
```bash
cd ActionChunkingwithTransformer
conda activate .act

python3 src/test.py \
  --ckpt_path './log/<tag>/policy_best.ckpt' \
  --mode test \
  --idx 0 \
  --output video \
  --device 0
```

**パラメータ説明:**
- `ckpt_path`: 学習済みモデルのパス
- `mode`: 'train' or 'test'
- `idx`: エピソードのインデックス
- `output`: 'video' or 'image'

結果は `./output/test/` に保存されます。

### Real Environment (Online Control)
```bash
cd ActionChunkingwithTransformer
conda activate .act

python3 src/rt_control_ACT.py \
  --ckpt_path './log/<tag>/policy_best.ckpt' \
  --control_freq 4 \
  --inference_freq 10 \
  --device 0
```

**パラメータ説明:**
- `control_freq`: 制御周波数 [Hz]
- `inference_freq`: 推論周波数 [Hz]

結果は `./output/online/<timestamp>/` に保存されます。

### XELAを使う靴下再把持モデルの実機推論（216次元）

ROS1の `rospy`、`cv_bridge`、`torobo_sensor_msgs` とACTのPyTorch環境を同じPythonから使える状態で起動します。ShareSetのXELAサーバーを起動した後、リポジトリ直下で次を実行します。直接接続には `websocket-client` を使います。

```bash
python3 src/rt_control_ACT.py --xela \
  --ckpt_path log/sock_regrasping/20261119_1931_35/policy_best.ckpt \
  --adoption_length 1 --control_freq 10 --device 0
```

- 既定では `ws://127.0.0.1:5000` と `:5001` の sensor 1 から各90値を読みます。接続先は `--xela-can0`、`--xela-can1` で指定できます。ShareSetの配信ノードを使う場合は、両CANの起動ログで sensor 1 を確認し、上のコマンドに `--tactile-topic /xela/tactile` を追加します。このトピックの鮮度はメッセージ受信時刻で判定され、各CANの更新時刻は取得できません。
- 入力は右カメラのRGB（320×240）、関節位置18、外部トルク18、触覚180（can0、can1の順、各30 taxelのxyz順）です。生の触覚を使ったACTの学習に合わせ、外部トルクと触覚を平滑化してからチェックポイント付属の `dataset_stats.npz` で標準化します。オンラインでは未来の値を使えないため、Savitzky–Golayの過去30点（トルク）・15点（触覚）の端点値を使います。
- 既定は10 Hz、先頭1行動を採用して再推論、190ステップです。`--adoption_length 2` なら1回の予測から先頭2行動を順に使います。時間アンサンブルは使用しません。初回と入力途絶後は30観測を蓄積してから推論します。
- 既定は推論とCSV記録です。`--execute` を追加すると、ShareSetと同じ腕・手首・左右グリッパーのコントローラに関節目標を送ります。mimic関節はURDFから計算し、関節範囲と実測からの変位を確認します。`output/online/act_xela_<日時>/inference.csv` に観測、予測、チャンク内の採用位置、送信した目標を保存します。


#### XELAでの Adaptive Action Chunking

`--aac-mode shadow` で普段の指令系列を維持して選択長を記録し、`--aac-mode adaptive` で通常のACT予測の先頭 `h_star` ステップを採用できます。既定は無効です。RGB・マスク・深度版で同じオプションを使えます。[校正・記録再生・設定例](docs/AAC_XELA.md) と [チャネル対応表](docs/AAC_CODEMAP.md) を参照してください。

#### v2の全体背景色拡張で学習したRGBモデル

背景をランダムな単色で塗る拡張は学習時に行い、実機推論には右カメラの元のRGB画像を使います。上記のROS1・XELA環境で、リポジトリ直下から次を実行すると推論結果をCSVに記録します。

```bash
python3 src/rt_control_ACT.py --xela \
  --ckpt_path log/sock_v2_updated_split/rgb_color_background_tactile_token/20261205_1544_26/policy_best.ckpt \
  --adoption_length 5 --control_freq 10 --device 0
```

オフライン検証と同じく、予測した50行動のうち先頭5行動を使ってから再推論します。実機に関節目標を送る場合は、末尾に `--execute` を追加します。

同じモデルで時間アンサンブル（temporal ensemble）を有効にして推論・記録するには、次を実行します。

```bash
python3 src/rt_control_ACT.py --xela \
  --ckpt_path log/sock_v2_updated_split/rgb_color_background_tactile_token/20261205_1544_26/policy_best.ckpt \
  --temporal-agg --temporal-agg-steps 1 --temporal-agg-weight 0.01 \
  --control_freq 10 --device 0
```

`--temporal-agg-steps 1` は毎制御ステップで再推論し、同じ時刻を対象とする複数の予測を重み付き平均します。係数 `0.01` では先に生成した予測ほど重みが大きくなります。上の例と同じ5ステップ間隔で再推論する場合は `--temporal-agg-steps 5` に変更します。

### SAM 2のマスクを使うXELA実機推論（216次元）

`src/rt_control_ACT_xela_mask.py` は右カメラから靴下を追跡し、チェックポイントの `image_mode` に応じて足マスクと輝度を追加します。ROS1・XELAの接続は上のRGB版と共通です。ShareSet版のSAM 2カメラ予測器、対応する重み、CUDAを使用します。

```bash
python3 src/rt_control_ACT_xela_mask.py \
  --ckpt_path log/sock_foot_luma/20261124_1722_40/policy_best.ckpt \
  --image_mode sock_foot_luma --device 0 --adoption_length 5 --control_freq 10 \
  --save-inputs
```

- `--image_mode` は省略すればチェックポイントから読み取ります。明示する場合は学習時と同じ `sock_only`、`sock_foot`、`sock_foot_luma` のいずれかを指定します。`sock_only` は靴下だけを追跡します。
- 最初の右カメラ画像で、ウィンドウ名の対象を左クリックし、除外点は右クリック、Enterで確定します。靴下、足の順に同じ静止画を使います。画面を使わない場合は、元画像のピクセル座標を `--sock-point X Y` と、足が必要な条件では `--foot-point X Y` で渡します。各オプションは複数回指定できます。
- 新しいチャンクを作るときだけ追跡し、同じ撮影フレームからマスクと輝度を生成します。採用済みの行動は制御周期で送り、その間に次のチャンクを並列に用意します。既定は10 Hzでチャンク先頭5行動を採用します。観測の期限は `--max-age`（既定0.5秒）です。期限を超えた新しいチャンクは破棄します。実行中の行動が残っている間は、その破棄で平滑化フィルタを最初からやり直すことはありません。対象マスクの欠落や消失では実行を終了するので、新しいフレームで対象を指定し直してください。
- 上のコマンドは推論と記録を行います。`--execute` を追加するとロボットに指令を送ります。`inference.csv` の `segmentation_ms` は新しいチャンクを作ったときのマスク処理時間で、採用済み行動を送るだけのステップでは 0 です。`image_age_ms` は行動を取得した時点での元画像の経過時間です。`--save-inputs` で各記録ステップのACT用画像を `inputs/` にも保存します。CSVの `chunk_offset` で先頭行動と後続行動を区別できます。
- 標準のSAM 2配置はcatkinワークスペースの `src/ShareSet/sam2_realtime` です。配置やモデルが異なる場合は `--sam2-root`、`--sam2-config`、`--sam2-checkpoint` で指定できます。

### 靴下・足の相対深度と輝度を使うXELA実機推論

`src/rt_control_ACT_xela_mask_depth.py` はチェックポイントの `config.yaml` から入力条件を読み取ります。深度モデルには `sock_foot_depth_luma` を使用します。従来の二値マスク3条件も指定できます。

```bash
python3 src/rt_control_ACT_xela_mask_depth.py \
  --ckpt_path "log/sock_foot_depth_luma/<学習日時>/policy_best.ckpt" \
  --device 0 --adoption_length 5 --save-inputs
```

`<学習日時>` は使用する学習結果のディレクトリ名に置き換えてください。起動後、最初の右カメラ画像で靴下と足を順に指定します。上のコマンドは推論と記録を行い、`--execute` を追加したときに実機へ指令を送ります。

深度モードでは、ACTが新しいチャンクを用意するときにSAM 2で追跡し、同じフレームでDepth Anything V2（ViT-S、入力サイズ518）を実行します。採用済みの行動を制御周期で送っている間に、次のチャンクの追跡と深度推定を並列に進めます。同一フレームから靴下の相対深度、足の相対深度、全画面の輝度の順で320×240の画像を作ります。深度の8ビット化には `dataset/raw_data/sock_regrasping_dataset_v1/train/depth.json` の固定範囲を使います。別データで学習した場合は対応するファイルを `--depth-range` で指定してください。深度モデルの既定配置はcatkinワークスペースの `src/ShareSet/Depth-Anything-V2` で、`--depth-root` と `--depth-checkpoint` で変更できます。

深度モードの `inference.csv` では `act_query` が新しいチャンクを推論したステップを示し、`depth_ms` に深度入力の作成時間を記録します。チャンクを再利用するステップでは `segmentation_ms` と `depth_ms` は 0 です。`--save-inputs` は採用したチャンクの推論に使った画像をステップ番号付きで保存します。

### v2の前景深度とRGB背景を使う学習・実機推論

合成済みv2データセットで同じモデルを学習するには、次を実行します。

```bash
python3 src/imitate_episodes.py \
  --dataset_dir dataset/prepro_data/sock_regrasping_dataset_v2_union_depth_rgb_lab_background \
  --ckpt_dir log/sock_v2_updated_split/union_depth_rgb_lab_background_tactile_token \
  --policy_class ACT --image_mode union_depth_rgb --state_dim 216 --separate_tactile_token \
  --chunk_size 50 --batch_size 8 --lr 3e-5 --num_epochs 1000 --seed 0 --device 0
```

`union_depth_rgb` のチェックポイントでは、右カメラの同一フレームを使ってSAM 2の前景マスクとDepth Anything V2の相対深度を計算します。前景に深度をグレースケールで入れ、背景にはカメラのRGBを使います。深度の8ビット変換にはチェックポイントと同じディレクトリの `depth.json` を使います。

```bash
python3 src/rt_control_ACT_xela_mask_depth.py \
  --ckpt_path log/sock_v2_updated_split/union_depth_rgb_lab_background_tactile_token/20261207_1958_41/policy_best.ckpt \
  --device 0 --control_freq 10 --adoption_length 5 --save-inputs
```

最初の右カメラ画像で、靴下、足、ロボットの左アーム、左グリッパー、右アーム、右グリッパーの順に指定します。左クリックで対象点、右クリックで除外点を追加し、対象ごとにEnterで確定します。座標を直接指定する場合は `--sock-point`、`--foot-point`、`--left-arm-point`、`--left-gripper-point`、`--right-arm-point`、`--right-gripper-point` に元画像の `X Y` を渡せます。

このコマンドは推論を記録します。`inputs/` の合成画像で指先と開口縁のマスクを確認できます。実機に関節指令を送る場合は `--execute` を追加します。

### Simulated experiments

We use ``sim_transfer_cube_scripted`` task in the examples below. Another option is ``sim_insertion_scripted``.
To generated 50 episodes of scripted data, run:

    python3 record_sim_episodes.py \
    --task_name sim_transfer_cube_scripted \
    --dataset_dir <data save dir> \
    --num_episodes 50

To can add the flag ``--onscreen_render`` to see real-time rendering.
To visualize the episode after it is collected, run

    python3 visualize_episodes.py --dataset_dir <data save dir> --episode_idx 0

To train ACT:
    
    # Transfer Cube task
    python3 imitate_episodes.py \
    --task_name sim_transfer_cube_scripted \
    --ckpt_dir <ckpt dir> \
    --policy_class ACT --kl_weight 10 --chunk_size 100 --hidden_dim 512 --batch_size 8 --dim_feedforward 3200 \
    --num_epochs 2000  --lr 1e-5 \
    --seed 0


To evaluate the policy, run the same command but add ``--eval``. This loads the best validation checkpoint.
The success rate should be around 90% for transfer cube, and around 50% for insertion.
To enable temporal ensembling, add flag ``--temporal_agg``.
Videos will be saved to ``<ckpt_dir>`` for each rollout.
You can also add ``--onscreen_render`` to see real-time rendering during evaluation.

For real-world data where things can be harder to model, train for at least 5000 epochs or 3-4 times the length after the loss has plateaued.
Please refer to [tuning tips](https://docs.google.com/document/d/1FVIZfoALXg_ZkYKaYVh-qOlaXveq5CtvJHXkY25eYhs/edit?usp=sharing) for more info.

