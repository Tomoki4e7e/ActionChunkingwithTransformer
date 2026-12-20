# 靴下再把持のモデル・データセット・評価記録の保存と復元

リポジトリのルートから実行します。送信先は非公開のモデルリポジトリ
`Prome4e7e/act-sock-models` です。ローカルの `log/` 以下の相対パスを維持します。
以下では `huggingface_hub` の入った仮想環境を使います。初回は `hf auth login` で認証してください。

## 送信前に確認する

```bash
source ~/hf_env/bin/activate
python scripts/hf_models.py upload --run 20261213_1837_30 --files
python scripts/hf_models.py upload --all
```

`upload` は `--apply` を付けるまで通信しません。`--run` は学習日時、`--all` は
`log/sock_v4/` で best と last が揃った全実験を指定します。実行時に毎回集計するので、
学習が完了したり評価記録を移動したりすると対象が変わります。

- 必須ファイルは `policy_best.ckpt`、`policy_last.ckpt`、`config.yaml`、`dataset_stats.npz` です。
- `dataset_stats.pkl`、`depth.json`、`start_metrics.csv`、`train_val_*.png` も存在すれば含めます。
- `config.yaml` に `tactile_empty_pattern` や `residual_tactile` がある実験では、読み込みに必要な
  `tactile_empty_pattern.npz` や `residual_tactile/` の3ファイルも必須とし、一緒に送ります。
- 中間の重みは `output/online/*/run.json`、`output/` のオフライン評価 CSV、
  `log/sock_v4/*/*/config.yaml` に実験名・日時・重みの名前が揃って記録されたものを選びます。
  評価記録が手元にない場合や全エポックの保存が必要な場合は `--all-epochs` を付けます。
- 画像データセットや W&B のフォルダは送信しません。正規化ファイルには
  `example_qpos` としてロボットの状態系列が含まれます。
- 送信用の設定では `init_ckpt` の絶対パスを `./log/sock_v4/...` に直します。元ファイルは変更しません。

## TacAug を1実験だけ保存して復元する

次の1行目で実際にアップロードします。2行目は別のディレクトリに復元します。

```bash
python scripts/hf_models.py upload --run 20261213_1837_30 --apply
python scripts/hf_models.py download --run 20261213_1837_30 --dest ./output/hf_restore
```

1実験につき1コミットで、各ファイルの SHA-256 を `metadata.json` に記録します。
復元時は同じコミットから全ファイルを一時ディレクトリに取得し、検証後に
`<dest>/sock_v4/<実験名>/<日時>/` に配置します。既存の実験フォルダは上書きしません。
別の PC で元の配置に戻すときは `--dest ./log`、保存時の版を指定するときは
`--revision <コミットID>` を使います。オフライン評価には設定内の `dataset_dir` に対応するデータも必要です。

## まとめて保存する

```bash
python scripts/hf_models.py upload --all --files
python scripts/hf_models.py upload --all --apply
```

同じパスに同じファイル一覧と `metadata.json` があれば、その実験をスキップします。
内容が異なる既存の実験があると停止します。途中で通信が切れたときは同じコマンドを再実行できます。
追加エポックも必要な場合は、初回の送信前に `--all-epochs` を選んでください。

## 前処理済みデータを別のPCに復元する

非公開データセット `Prome4e7e/act-sock-datasets` への読み取り権限が必要です。
学習・評価コードが参照する `dataset/prepro_data/sock_regrasping_dataset_v4_rgb/` に
全分割を復元するには、約18.1 GBに加えて一時ファイル用の空き領域を確保してください。
既存のデータセットフォルダは上書きしません。

```bash
source ~/hf_env/bin/activate
python scripts/hf_dataset.py download --dest ./dataset/prepro_data
```

特定の版を取得する場合は `--revision <コミットID>` を指定します。
[初回保存版（140エピソード、47,092フレーム）](https://huggingface.co/datasets/Prome4e7e/act-sock-datasets/tree/f24d76f82e9e7c5105bca962baa6025e805b7603/sock_regrasping_dataset_v4_rgb)
のコミットIDは `f24d76f82e9e7c5105bca962baa6025e805b7603` です。
1分割だけ確認する場合は、学習用の場所と異なる空のフォルダを使ってください。
分割の候補は `train`、`test`、`eval` です。各分割に共通するファイルも取得します。

```bash
python scripts/hf_dataset.py download --split eval --dest ./output/hf_dataset_check
```

## 前処理済みデータを保存・照合する

```bash
python scripts/hf_dataset.py upload
python scripts/hf_dataset.py upload --apply
python scripts/hf_dataset.py verify
```

1行目はローカルのファイル一覧と容量の確認、2行目は実際の送信、3行目は
手元のデータと保存済みデータの照合です。送信先の同名フォルダがある場合は照合だけを行います。

対象は `dataset.json`、`scene_shift_fit.npz` と各分割の8ファイルです。
RGB画像、ロボット状態、エピソード境界、切り出し区間、靴下・足・ロボット・
グリッパーのマスクを含みます。`dataset.json` に記載された前処理元の
`raw_data/` や実機実験の記録は含みません。

保存時は26ファイルと SHA-256 一覧 `sha256.json` を1コミットにまとめます。
送信後の照合では Hub 上のサイズと LFS の SHA-256 または Git のオブジェクトIDを確認します。
ダウンロード時は同一コミットから取得し、各ファイルの SHA-256 を検証してから配置します。

## 実機記録と評価結果

非公開データセット [Prome4e7e/act-sock-evaluation](https://huggingface.co/datasets/Prome4e7e/act-sock-evaluation/tree/main) に次の構成で保存します。

| Hub 上のパス | 内容と復元先 |
|---|---|
| `evaluation_index.csv` | 実験名、tar のパス、入力画像数、推論 CSV のバイト数、run.json と AAC 記録の有無 |
| `online/<実験名>.tar` | 実機記録。展開すると `output/online/<実験名>/` ができます |
| `online_eval/v4_rgb/online/` | 既存コードで読み込む8ファイル。`dataset/online_eval/v4_rgb/online/` に配置します |
| `online_eval/v4_rgb/sheets.tar` | 評価画像の一覧。展開先は `dataset/online_eval/v4_rgb/sheets/` です |
| `results/*.tar` | グループ別の評価結果。展開先は `output/<グループ名>/` です |
| `results/` 直下の画像や表 | 元の `output/` 直下のファイル |
| `sha256.json` | 上記の保存ファイルのサイズとハッシュ値 |

[初回保存版](https://huggingface.co/datasets/Prome4e7e/act-sock-evaluation/tree/c6a750df1d56c1f96ffaf23ab4b0212bc6a43512)
には実機記録344件があり、推論 CSV にデータ行があるのは314件です。ヘッダーのみの28件と空の2件も履歴として含みます。
前処理済みの評価データは52件、合計30,965ステップです。

[12月15日更新版](https://huggingface.co/datasets/Prome4e7e/act-sock-evaluation/tree/5aa1c963a7cb6a6a615d2f06db1a52326ba9bf44)
は初回の344件と追加の64件、合計408件を含みます。前処理済みの評価データは83件、49,565ステップです。

実機記録にはカメラ画像やロボットの状態系列が含まれます。解析用の Python ファイル、キャッシュ、
前処理の実行ログ、`output/hf_*` にある復元コピーは送信対象から外しています。

### 実機記録を1件だけ復元する

リポジトリのルートから実行してください。例では空の作業フォルダを作り、同じコミットのハッシュ一覧と照合してから展開します。

```bash
source ~/hf_env/bin/activate
python - <<'PY'
import hashlib, json, tarfile, tempfile
from pathlib import Path
from huggingface_hub import HfApi

repo = "Prome4e7e/act-sock-evaluation"
name = "online/eval_taclast_normal_10cm_01.tar"
api = HfApi(token=True)
revision = "5aa1c963a7cb6a6a615d2f06db1a52326ba9bf44"
def fetch(filename):
    return Path(api.hf_hub_download(repo, filename, repo_type="dataset", revision=revision))

expected = json.loads(fetch("sha256.json").read_text())[name]["sha256"]
path = fetch(name)
with path.open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
        raise ValueError("SHA-256 mismatch")
Path("output").mkdir(exist_ok=True)
dest = tempfile.mkdtemp(prefix="hf_eval_", dir="output")
with tarfile.open(path) as tar:
    tar.extractall(dest, filter="data")
print(dest)
PY
```

### 保存対象の確認と送信

```bash
python scripts/hf_evaluation.py
python scripts/hf_evaluation.py --apply
```

1行目はローカルの集計です。2行目は非公開設定と前回のハッシュ一覧を確認し、新規実験を追加します。
途中で停止した場合も同じコマンドで再開できます。保存済みの同一ファイルは照合だけを行います。

- `online/*.tar` は上書きしません。差があれば保存済みの `run.json` を使い、一時ファイルとして再構築します。
  その結果が保存済みの tar と完全に一致した場合だけ、警告を出して保存済みの記録を維持します。
  画像、CSV、AAC 記録などにも差がある場合は停止します。ローカルの実験フォルダは変更しません。
- `online_eval/`、`results/`、実験一覧、ハッシュ一覧は、変更分を最後の1コミットで更新します。
  以前の版はコミットIDを指定して取得できます。前回の一覧と Hub の内容に不整合がある場合や、
  手元の保存対象から既存の実験や集計ファイルが欠落している場合は停止します。
- 完了時の `Verified` 行に、全体の照合件数と復元に使えるコミットIDが表示されます。

### TAC12K の記録に関する注意

`eval_tac12k_normal_5cm_01` は [実験メモの第9節](real_robot_sceneshift.md#L225) にあるとおり、
12月14日の TAC12K の測定です。翌日の起動で手元の `run.json` だけが SS16K の設定に変わりました。
元の記録は初回保存版の `online/eval_tac12k_normal_5cm_01.tar` にあります。
12月15日に作成された `online_eval/v4_rgb/online/episodes.csv` と
`output/real_eval/sceneshift_1215.csv` の当該行も SS16K を指しています。
これらの表は保存時点のままなので、SS16K の成績にこの実験を含めないでください。

## オフラインテスト

```bash
python -m unittest discover -s tests -p 'test_hf_*.py' -v
```
