# XELA ACT と Adaptive Action Chunking の接続点

対象は216次元の靴下タスク。実機側の入口は `src/rt_control_ACT_xela.py` と、その `ChunkPolicy` を継承するマスク・深度版。旧36次元の `rt_control_ACT.py` は別の関節順と制御ループを使う。

|役割|実装と確認結果|
|---|---|
|記録と教師信号|ShareSet の angle.csv は link_position。 `src/prepare_sock_v4_rgb.py` が角度18・外部トルク18・XELA180の順に結合する。v4 の dataset.json でも同じ構成。 `src/utils.py:EpisodicDataset` は時刻 t の状態を入力、同じ配列の t+1 以降を絶対値の教師にする。|
|正規化|dataset_stats.npz の qpos_mean/std は入力、action_mean/std は教師と逆変換用。AAC の変位の原点には、物理単位の現在位置を action_mean/std で変換して使う。|
|観測|RGBまたは生成済みマスク・深度画像1枚。resize後の形状は [1,1,3,240,320]、0–1。ACTPolicy が ACTImageInput で正規化する。オンラインの StateFilter は観測ごとに外部トルク30点・触覚15点の末端推定を1回更新し、角度と結合する。policy 入力は [1,216] のスナップショット。|
|Policy と CVAE|src/policy.py の ACTPolicy が L1・KL・任意の attention loss を計算。src/detr/models/detr_vae.py の DETRVAE.forward は教師ありで posterior の再パラメータ化、推論時は32次元のゼロを latent_out_proj に渡す。separate_tactile_token 使用時は先頭36と残り180を別々に射影する。チェックポイントの parameter / buffer を追加する必要はない。|
|出力と指令|[B,H,216]。H は config.yaml の num_queries（v4 RGB例は50）。先頭18だけを逆正規化後に ToroboCommands.send に渡す。左右とも arm 1–7 は回転関節（rad）、finger は URDF の prismatic joint（m）、mimic の指令はURDFから再計算する。|
|スケジュール|RGB の ChunkPolicy.step は固定長 deque、temporal 時は一定間隔の再推論と重み付き平均。マスク・深度の ChunkPrefetch は残りステップの実行中に次チャンクを用意する。AAC実行では使い切った直後の観測で再推論する必要がある。|
|時刻と指令経路|標準10 Hz。ROS callback とXELA bus は非同期。Observations.snapshot が各ソースの鮮度と新規画像を確認し、制御ループから同期的に send を呼ぶ。send は指のclip、mimic再構成、URDF範囲検査、JointTrajectoryのpublishを担当。アプリ側の独立した非常停止や速度制限はこの関数には見当たらない。|
|設定|学習時の config.yaml、dataset_stats.npz、既存の実機 argparse。RGB・マスク・深度で controller_parser を共有する。|

## 指令のチャネル対応

下表の action index と qpos index は同じ。対応の根拠は教師を作る同一の robot_states 配列、Observations.robot の JOINT_NAMES による並び替え、ToroboCommands の COMMAND_GROUPS。

|チャネル（両端を含む）|意味|AACの既定グループ|
|---|---|---|
|0–6 / 9–15|左 / 右の arm joint 1–7|左右別々の7次元連続分布|
|7 / 16|左 / 右の指開度|左右別々の1次元連続分布|
|8 / 17|左右の従属指|対象外|
|18–35 / 36–215|外部トルク / XELA|観測と学習済み出力に含まれる。関節変位・entropy の対象外|

XELA は CAN0、CAN1 各90値。画像、状態フィルタ、SAM追跡、深度処理は観測側にあり、候補サンプル間で共通のテンソルを使える。
