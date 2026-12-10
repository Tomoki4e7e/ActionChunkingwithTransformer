# XELA ACT の Adaptive Action Chunking

216チャネルのACTチェックポイントを再学習せずに使用する。再計画時に同じ画像・関節・外部トルク・触覚を条件として、標準正規のCVAE latent から候補を生成する。候補の分散が表すのは、この学習済みモデルの latent に対する出力の変化。実際に採用するのは通常のゼロ latent による予測の先頭部分。

## 校正と記録データでの確認

リポジトリ直下で実行する。校正は実長内の全訓練遷移を使う。ここでは4ステップ先での左右の腕・指の正規化変位の和の中央値を採用した。基準ステップは `--h-ref` で変更できる。データセット、グループ、重み、正規化統計を変えた場合は、その組み合わせで校正する。

```bash
CKPT=log/sock_v4/rgb_tactile_token/20261209_1830_13/policy_best.ckpt
python src/aac_offline.py calibrate --ckpt_path "$CKPT" --h-ref 4 --output output/aac/calibration
ALPHA=$(python -c "import json; print(json.load(open('output/aac/calibration/calibration.json'))['motion_alpha'])")
python src/aac_offline.py replay --ckpt_path "$CKPT" --split eval --episode 0 --device 0 \
  --aac-mode adaptive --aac-motion-alpha "$ALPHA" --output output/aac/adaptive
python src/aac_offline.py replay --ckpt_path "$CKPT" --split eval --episode 0 --device 0 \
  --aac-mode shadow --aac-motion-alpha "$ALPHA" --adoption_length 5 --pace-hz 10 --output output/aac/shadow
```

`replay` はオンラインと同じ XELA チャンク選択・指令前の逆正規化を通し、記録済みの画像と状態を時系列に入力する。教師の次フレームとの腕の平均絶対誤差は rad、指開度は m で別々に記録する。比較条件は `--aac-mode off --adoption_length 1`（既定）、固定長の例は `--adoption_length 5`、時間アンサンブルは `--temporal-agg`、entropy のみは `--aac-mode adaptive --aac-entropy-only`。比較には同じ記録、エピソード、シードを使う。

## ROSの入口

```bash
python src/rt_control_ACT.py --xela --ckpt_path "$CKPT" --adoption_length 5 \
  --aac-mode shadow --aac-motion-alpha "$ALPHA" --control_freq 10 --device 0
```

上記はセンサー入力を使う記録モード。既存の `--execute` が指令送信を制御する。マスク・深度版も各コントローラの既存コマンドに同じAACオプションを加える。shadow は固定長または時間アンサンブルで動作し、診断を1ワーカーで計算する。ワーカーが前回分を処理中なら `shadow_busy` を記録するため、診断の欠測数を確認できる。同じGPUを使うため実機のタイミングは実測が必要。

`--aac-mode adaptive` は選択した長さを使い切った時点の最新観測で再計画する。マスク・深度の先読みはこのモードで停止し、追跡と深度推定を再計画時に1回行う。実機の段階導入では、shadow 確認後、`--aac-max-chunk-size` で上限を絞って評価する。adaptive と `--temporal-agg` の同時指定は設定エラーになる。

## チェックポイントの config.yaml で設定する場合

次は既定のグループと設定例。既存ファイルにこの節がなくても利用できる。CLI が指定された項目を上書きする。`max_chunk_size: null` は学習済みの全長 H を表す。fallback の既定値は最小チャンク長。

```yaml
adaptive_chunking:
  enabled: false
  shadow: false
  num_samples: 20
  candidate_batch_size: 5
  covariance_eps: 1.0e-6
  min_chunk_size: 2
  max_chunk_size: null
  fallback_h: 2
  use_motion_constraint: true
  motion_alpha: null
  entropy_groups: &joints
    - {name: left_arm, indices: [0, 1, 2, 3, 4, 5, 6]}
    - {name: left_finger, indices: [7]}
    - {name: right_arm, indices: [9, 10, 11, 12, 13, 14, 15]}
    - {name: right_finger, indices: [16]}
  motion_groups: *joints
  collapse_threshold: 1.0e-5
  log_diagnostics: true
```

各グループの `weight` は既定で1。現在位置と絶対目標に同一の action 正規化を適用する。各時刻で群ごとに正則化した不偏共分散の `slogdet` を求める。接頭部平均の増加が最大となる直前の長さが `h_entropy`、変位が `motion_alpha` を初めて超える長さが `h_motion`（未到達なら H）。両者の大きい方を設定範囲に収めて実行する。候補・entropy の数値異常時は理由と固定 fallback 長を記録する。通常の指令予測が非有限なら既存の指令経路に渡す前にエラーになる。

## 診断と再描画

実行ごとに新しい出力先を指定する。AACの既定ログ `aac.jsonl` に設定、ウォームアップ、各再計画の entropy・prefix 平均・差分・変位、選択長、関節別・時刻別の候補標準偏差、推論・サンプリング・計算時間を保存する。CUDAメモリはプロセス内の PyTorch ピーク割り当て量。ウォームアップには候補バッチと線形代数ライブラリの初期化を含む。`total_ms` はポリシー呼び出しから診断値をCPUに戻すまでで、センサー受付、SAM・深度、ROS送信は含まない。

オフラインでは `summary.json`、各時刻の採用位置と予測関節を含む `trajectory.npz`、将来時刻とエピソード全体の5つの診断図をまとめた `diagnostics.png` を出力する。次の例は3回目の有効な再計画を描画する。

```bash
python src/aac_offline.py plot output/aac/adaptive/aac.jsonl --event-index 2 --output output/aac/query_2.png
```

## v4 RGBでの記録再生結果

上記のチェックポイント（separate_tactile_token、H=50）を使用した。訓練100エピソードから求めた `motion_alpha` は0.5628591。評価は校正に含めていない eval エピソード0の225遷移、RTX 5090、seed 1、マイクロバッチ5。時間はウォームアップ後、画像・状態の準備とログ書き込みを含む `ChunkPolicy.step` の再計画呼び出しの中央値。

|条件|再計画回数|選択長の範囲|再計画 ms|腕 MAE (rad)|指 MAE (m)|
|---|---:|---:|---:|---:|---:|
|既存固定長1|225|1|4.1|0.06108|0.00185|
|固定長5|45|5|4.1|0.06197|0.00212|
|時間アンサンブル（毎ステップ）|225|毎ステップ|4.2|0.07682|0.00498|
|entropy のみ、N=20|8|10–49|24.6|0.07737|0.00597|
|entropy + 変位、N=5|9|2–49|11.0|0.07853|0.00480|
|entropy + 変位、N=10|10|2–49|15.6|0.07249|0.00237|
|entropy + 変位、N=20|8|10–49|24.8|0.07737|0.00597|

N=20 の選択長は順に 19, 26, 49, 28, 10, 37, 28, 49。最後のチャンクはエピソード終端で打ち切った。GPUメモリのピークは405.2 MiB、候補の関節標準偏差の平均は再計画間の中央値で0.00369（正規化単位）。8回とも有限で fallback は0回。初回のCUDA線形代数初期化を含めると約1.14秒かかったため、実装では初期化をウォームアップに移した。その後の再計画呼び出しの最大は29.2 msだった。

この軌道では校正値の0.5、1、1.5、2倍のすべてで `h_motion <= h_entropy` となり、移動量制約は選択長を変えなかった。再計画回数は減ったが、腕・指とも固定長5より記録上の次フレームとの誤差が増えた。N=5 は7次元の腕グループよりサンプル数が少なく、共分散の正則化に依存する。

固定長5のshadowを10 Hzで記録再生した結果、全225ステップの指令前の関節予測・チャンク内位置が固定長5と完全一致した。45回の診断を保存し、欠測は0回。実機の成功率、閉ループでの接触挙動、ROS・カメラを含む遅延は今回の測定範囲外。

生の結果は `output/aac_v4_validation/calibration/` と `output/aac_v4_validation/warmed/<条件>/` に保存した。
