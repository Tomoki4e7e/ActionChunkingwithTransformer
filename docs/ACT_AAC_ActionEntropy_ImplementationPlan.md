# ACT への Action-Entropy ベース Adaptive Action Chunking 導入計画

## 0. この文書の目的

本計画は、以下の Adaptive Action Chunking (AAC) を、既存の ACT ベース実装へ導入するための実装指示書である。

- AAC 論文: *Adaptive Action Chunking at Inference-time for Vision-Language-Action Models*
  - https://arxiv.org/html/2604.04161v2
- ACT upstream:
  - https://github.com/tonyzhaozh/act.git

対象コードは upstream ACT から大幅に改変されており、特に**触覚センサ入力の導入によって policy/model/inference の入出力経路が変更されている可能性が高い**。したがって、本計画では upstream のファイル名や関数名をそのまま前提にしてはならない。

また、本システムの action は Cartesian なグリッパー位置・姿勢ではなく、**ロボットアームの関節角度 target** である。このため、AAC 論文の translation / rotation / gripper を前提とした Action Entropy および Minimum Action Magnitude を、**joint-space 用に置き換える**。

この文書を受け取った AGENT は、最初にローカルリポジトリを探索して現在の実装を把握し、その結果に合わせて実装位置を決定すること。

---

# 1. ゴール

既存 ACT の学習方法・学習済み checkpoint を可能な限り変更せず、推論時に以下を行えるようにする。

1. 現在観測から ACT が持つ CVAE latent prior を複数サンプルする。
2. 同一観測に対して `N` 個の action chunk を生成する。
3. 各未来 timestep における joint action の分布から Action Entropy を計算する。
4. chunk prefix ごとの平均 entropy を計算する。
5. entropy の最大変化点から `h_entropy` を求める。
6. joint-space の Minimum Action Magnitude から `h_motion` を求める。
7. `h_star = max(h_entropy, h_motion)` として今回実行する chunk 長を決める。
8. ACT の通常の deterministic prediction (`z = 0`) から得た nominal chunk の先頭 `h_star` step のみ実行する。
9. `h_star` step 後、新しい画像・関節状態・触覚情報を取得して再推論する。

概念図:

```text
                     同一 observation
           image / qpos / tactile / ...
                           |
             +-------------+-------------+
             |                           |
        deterministic                 stochastic
          z = 0                      z_i ~ N(0,I)
             |                           |
       nominal chunk            N candidate chunks
             |                           |
             |                    Action Entropy
             |                           |
             |                      h_entropy
             |                           |
             |             joint-space motion magnitude
             |                           |
             |                       h_motion
             |                           |
             +---------------> h_star = max(...)
                                      |
                         nominal_chunk[:h_star]
                                      |
                                  execute
                                      |
                         acquire new observation
                                      |
                                   replan
```

---

# 2. 非ゴール / 初期実装で行わないこと

初期実装では以下を行わない。

- ACT の再学習を必須条件にしない。
- tactile encoder の構造を変更しない。
- tactile signal 自体の entropy を Action Entropy に加えない。
- ACT の action representation を Cartesian action に変更しない。
- action chunk の学習 horizon `H` を動的に変更しない。
- entropy に基づいて N 候補のうち「最も良い chunk」を選ぶ処理は入れない。
- Temporal Ensembling と AAC を同時に有効化しない。
- 性能最適化のための大規模 refactor を最初から行わない。

まず「既存 ACT の nominal prediction を変えずに、何 step 実行するかだけを AAC で変える」実装を成立させることを最優先とする。

---

# 3. upstream ACT から確認できる重要事項

upstream ACT では概ね以下の構造になっている。

- `policy.py`
  - `ACTPolicy`
  - train / inference のラッパ
- `detr/models/detr_vae.py`
  - `DETRVAE`
  - CVAE latent
- `imitate_episodes.py`
  - evaluation / rollout
  - `query_frequency`
  - `temporal_agg`
- inference 時の元 ACT は latent を標準正規からランダムに生成せず、基本的に `z = 0` を decoder に入れて deterministic chunk を生成する。
- non-temporal-aggregation の upstream evaluation は、固定 `query_frequency = num_queries` で chunk を順次実行する。
- temporal aggregation を有効にすると毎 timestep query して複数 chunk の prediction を重ねる。

ただし、**これらのファイル名・引数・次元数・観測 modality はローカル改変版にそのまま存在するとは限らない**。

---

# 4. Phase 0: 実装前のリポジトリ調査

## 4.1 最重要ルール

実装開始前に、AGENT はローカルリポジトリの現在の data flow を確認すること。

upstream の `policy.py` や `detr_vae.py` に直接 patch を当てる前提で進めてはいけない。

以下の「役割」を持つコードを特定する。

### A. Policy wrapper

探すもの:

- 学習時に model を呼んで loss を計算する箇所
- 推論時に action chunk を返す箇所
- image normalization
- tactile preprocessing
- qpos preprocessing

検索例:

```bash
rg "class .*Policy|ACTPolicy|configure_optimizers|kl_weight|kl_divergence"
rg "actions is not None|is_training|inference"
```

### B. CVAE / latent の生成箇所

探すもの:

- `latent_dim`
- `mu`
- `logvar`
- `reparametrize`
- training 時の posterior sampling
- inference 時の latent
- `latent_out_proj`

検索例:

```bash
rg "latent_dim|latent_sample|latent_out_proj|reparametrize|logvar|mu"
```

特に以下に相当する処理を見つける。

```python
if training:
    z = reparameterize(mu, logvar)
else:
    z = zeros(...)
```

### C. action chunk の shape と意味

コード上で以下を確定する。

```text
model output shape = [B, H, D_action]
```

確認項目:

- `H`: training chunk horizon
- `D_action`: action dimension
- 各 index がどの joint に対応するか
- 左右 arm を含むか
- gripper joint を含むか
- action が absolute target joint angle か delta joint angle か
- 単位が rad か
- model output が normalized space か physical space か

**ここは推測禁止。dataset loader、normalization stats、robot command 発行箇所まで追うこと。**

### D. 現在観測の構造

以下を確認する。

```text
qpos
images
tactile
その他の proprioception
history / temporal stack
```

触覚について特に確認する。

- raw taxel か feature か
- tensor shape
- batch dimension
- time/history dimension
- normalization の位置
- policy wrapper に渡す前に feature 化されるか
- model 内で encoder に入るか

### E. rollout / real robot control loop

探すもの:

```bash
rg "query_frequency|num_queries|temporal_agg|all_time_actions"
rg "env.step|target_qpos|publish|command|set_joint"
```

確認項目:

- 現在 policy を何 timestep ごとに query しているか
- query 後の chunk をどこに cache しているか
- Temporal Ensembling を使用しているか
- real robot command が同期 / 非同期のどちらか
- control period
- observation timestamp
- tactile timestamp
- emergency stop / joint limit / safety filter の位置

### F. checkpoint compatibility

model の `state_dict` key を確認し、新規 learnable parameter を追加しない方針で進める。

---

# 5. Phase 0 の成果物

実装に入る前に、AGENT は短い `AAC_CODEMAP.md` あるいは同等のメモを作成する。

最低限以下を記載する。

```text
Policy wrapper:
  path:
  class/function:

CVAE model:
  path:
  class/function:

Inference latent generation:
  path:
  current behavior:

Observation inputs:
  image:
  qpos:
  tactile:
  other:

Action:
  shape:
  meaning:
  joint ordering:
  normalization:
  physical unit:

Inference loop:
  path:
  function:
  current query schedule:
  temporal aggregation:

Action post-process:
  path:
  function:

Robot command:
  path:
  function:

Existing config system:
  path:
  format:
```

この mapping が完成するまで AAC の本実装を開始しない。

---

# 6. 実装方針の中心

## 6.1 学習処理は変更しない

AAC 論文と同様、chunk length の適応は inference-only とする。

既存:

```text
training:
    observation + future actions
        -> CVAE posterior
        -> sampled latent
        -> action chunk
        -> reconstruction + KL
```

は変更しない。

学習時の:

```text
num_queries
chunk_size
action horizon H
loss
KL weight
```

も変更しない。

既存 checkpoint をそのままロードできることを必須条件とする。

---

# 7. CVAE inference API の拡張

## 7.1 目的

元 ACT では inference 時に概ね:

```python
z = torch.zeros(B, latent_dim)
```

を使う。

AAC では entropy estimation 用として:

```python
z_i ~ N(0, I)
```

を N 個生成できる必要がある。

ただし既存 behavior を壊さないため:

- `latent_sample=None` -> 従来通り `z=0`
- `latent_sample` 指定 -> その latent を使用

とする。

## 7.2 推奨 API

実際の class / path は Phase 0 の調査結果に合わせる。

概念的には:

```python
def forward(
    self,
    ...existing_observation_args,
    actions=None,
    is_pad=None,
    latent_sample=None,
):
    is_training = actions is not None

    if is_training:
        # existing posterior path
        mu, logvar = ...
        z = reparametrize(mu, logvar)

    else:
        if latent_sample is None:
            # exact backward-compatible behavior
            z = torch.zeros(
                batch_size,
                self.latent_dim,
                device=...,
                dtype=...,
            )
        else:
            assert latent_sample.shape == (batch_size, self.latent_dim)
            z = latent_sample

    ...
```

## 7.3 checkpoint 互換性

この変更では新しい `nn.Parameter` / `nn.Module` を追加しない。

したがって旧 checkpoint の:

```python
load_state_dict(...)
```

が従来どおり通る構造を維持する。

---

# 8. Policy wrapper に candidate sampling API を追加

既存 `__call__()` の train/inference semantics を大きく変えない。

可能であれば別 API として追加する。

例:

```python
predict_chunk(...)
sample_action_chunks(...)
```

## 8.1 nominal chunk

既存と完全互換の:

```python
nominal_chunk = policy.predict_chunk(
    observation,
    latent_sample=None,   # -> z = 0
)
```

を生成する。

shape:

```text
[1, H, D_action]
```

## 8.2 entropy estimation candidates

```python
z = torch.randn(
    N,
    latent_dim,
    device=device,
    dtype=dtype,
)
```

から:

```text
candidate_chunks.shape == [N, H, D_action]
```

を得る。

## 8.3 tactile 入力に関する重要条件

N 個の candidate は**同一 observation 条件**で比較しなければならない。

したがって:

- image は N 個すべて同じ snapshot
- qpos は N 個すべて同じ値
- tactile は N 個すべて同じ snapshot / history
- その他の state も同じ
- data augmentation は inference 時 OFF
- dropout は `model.eval()` により OFF

とする。

candidate 間の違いは原則として latent `z_i` のみとする。

触覚が `[B, T, ...]` の history tensor であれば、**batch dimension B のみ repeat** し、time dimension T を増やしてはいけない。

---

# 9. candidate の batch 化

最初の実装では correctness を優先する。

入力を:

```text
B=1 -> B=N
```

に repeat して一括 forward できるならそうする。

例:

```python
qpos_n = qpos.repeat(N, ...)
image_n = image.repeat(N, ...)
tactile_n = tactile.repeat(N, ...)
```

ただし、実際の tensor rank に合わせて batch dimension のみ repeat すること。

## 9.1 OOM 対策

画像・触覚 encoder が重く、N 倍 batch で GPU memory が不足する場合に備え:

```text
num_samples = N
candidate_batch_size = M
```

を分ける。

例:

```text
N = 20
M = 5

4 micro-batches x 5 samples
```

すべての chunk を collect してから entropy を計算する。

## 9.2 最適化は Phase 2

もし model が:

```text
observation encoder
    ->
shared context feature
    ->
latent-conditioned decoder
```

に明確に分離できる場合、将来的には image / tactile features を1回だけ encode し、decoder だけ N latent で回す。

ただし初期実装でこれを目的に大規模 refactor しない。

---

# 10. Action Entropy の joint-space 化

## 10.1 entropy を計算する空間

**model output の normalized action space を第一候補とする。**

理由:

- joint ごとの可動範囲差の影響を抑えられる。
- covariance が特定 joint の scale に支配されにくい。
- `action_std` で既に学習用 normalization されている場合、その尺度を利用できる。

従って基本フローは:

```text
model raw output
    |
    +--> Action Entropy
    |
    +--> post_process -> physical joint angles -> robot command
```

とする。

## 10.2 action group を明示的に設定する

全 joint を1つの高次元 Gaussian として計算すると、sample 数に対して covariance rank が不足しやすい。

特に:

```text
D_action = 14
N = 10
```

では empirical covariance は rank deficient になる。

そのため joint group ごとに entropy を計算し、和を取る方式を推奨する。

例:

```text
left_arm:  [0,1,2,3,4,5,6]
right_arm: [7,8,9,10,11,12,13]
```

実際の index は Phase 0 で確認する。

もし gripper joint が action に含まれる場合も、実際の表現を確認する。

- continuous joint angle / position -> continuous entropy
- binary open/close -> discrete entropy
- 今回の対象が arm joints のみ -> arm groups のみ

config 例:

```yaml
adaptive_chunking:
  entropy_groups:
    - name: left_arm
      indices: [0, 1, 2, 3, 4, 5, 6]
    - name: right_arm
      indices: [7, 8, 9, 10, 11, 12, 13]
```

---

# 11. Continuous Joint Action Entropy

N 個の candidate の timestep `k`、group `g` に対して:

```text
X[k,g] = candidate_chunks[:, k, group_indices]
shape = [N, d_g]
```

empirical covariance:

```text
Sigma[k,g]
```

を計算する。

Gaussian differential entropy:

```text
E[k,g]
  = 0.5 * log((2*pi*e)^d_g * det(Sigma[k,g]))
```

数値実装では determinant を直接使わない。

```python
cov = centered.T @ centered / (N - 1)
cov = cov + eps * I

sign, logabsdet = torch.linalg.slogdet(cov)

entropy = 0.5 * (
    d * log(2*pi*e)
    + logabsdet
)
```

timestep ごとの total entropy:

```text
E[k] = sum_g E[k,g]
```

## 11.1 regularization

設定値:

```text
covariance_eps = 1e-6
```

から開始する。

ただし dtype、normalization scale に応じて:

```text
1e-6
1e-5
1e-4
```

を比較可能にする。

## 11.2 sample 数

論文標準を参考に:

```text
N = 20
```

をデフォルト候補とする。

ただし real-time latency と GPU memory を測定して:

```text
N = 5
N = 10
N = 20
```

を比較する。

最低条件として:

```text
N > max(entropy_group_dimension)
```

を推奨する。

満たさない場合も regularization により計算は可能だが、entropy が regularization に強く依存するため warning を出す。

---

# 12. entropy utility は独立 module にする

既存 model code に entropy 計算を埋め込まない。

例:

```text
adaptive_chunking.py
```

あるいは既存 repository の utility 構成に合わせた module に:

```python
compute_gaussian_entropy(...)
compute_step_entropies(...)
compute_cumulative_entropy(...)
select_entropy_horizon(...)
compute_joint_motion_horizon(...)
select_adaptive_horizon(...)
```

をまとめる。

これにより unit test を model / robot なしで実行できるようにする。

---

# 13. cumulative entropy と h_entropy

各 timestep の entropy:

```text
E[0], E[1], ..., E[H-1]
```

から chunk length `h` に対する平均:

```text
E_bar(h) = mean(E[0:h])
```

を計算する。

実装:

```python
prefix_sum = torch.cumsum(step_entropy, dim=0)

h = torch.arange(
    1,
    H + 1,
    device=step_entropy.device,
)

mean_entropy = prefix_sum / h
```

次に:

```python
delta = mean_entropy[1:] - mean_entropy[:-1]
```

を計算する。

論文式:

```text
h_entropy = argmax_h(E_bar(h+1) - E_bar(h))
```

に合わせる。

Python の index に注意:

```python
idx = torch.argmax(delta).item()
h_entropy = idx + 1
```

`delta[0]` は:

```text
E_bar(2) - E_bar(1)
```

なので、その直前の chunk size は `h=1`。

## 13.1 clamp

必ず:

```python
h_entropy = clamp(
    h_entropy,
    min_chunk_size,
    max_chunk_size,
)
```

する。

初期値候補:

```text
min_chunk_size = 2
max_chunk_size = H
```

`min_chunk_size` は論文の action magnitude lower bound とは別の安全用 hard clamp として扱う。

---

# 14. Joint-space Minimum Action Magnitude

AAC 論文 Appendix A の magnitude は Cartesian delta action 用であり、そのまま使用してはいけない。

本システムでは action が**absolute target joint angles**である前提で、現在関節角から未来 target までの joint-space displacement として定義する。

## 14.1 推奨定義

現在の physical joint angle:

```text
q_current
```

nominal chunk:

```text
q_hat[0:H]
```

に対し、まず action normalization と同じ空間へ変換する。

action と qpos の dimension / ordering が一致している場合:

```python
q_current_action_norm = (
    q_current - action_mean
) / action_std
```

nominal model output が既に normalized action なら:

```text
q_hat_norm[l-1]
```

をそのまま使う。

group ごとに:

```text
m_g(l) = ||q_hat_norm[l-1, g] - q_current_action_norm[g]||_2
```

total:

```text
m(l) = sum_g w_g * m_g(l)
```

初期値:

```text
w_g = 1
```

とする。

これは論文で translation / rotation 等の component magnitude を加算している考え方の joint-space 対応版である。

## 14.2 qpos と action の次元が一致しない場合

推測で slice してはいけない。

明示的な mapping を作成する。

例:

```yaml
adaptive_chunking:
  action_to_qpos_indices:
    action: [0, 1, 2, 3, 4, 5, 6]
    qpos:   [0, 1, 2, 3, 4, 5, 6]
```

左右 arm / gripper が混在する場合も明示する。

helper として:

```python
get_current_action_reference(observation)
```

を用意し、現在の physical joint state を action ordering に変換する設計を推奨する。

---

# 15. h_motion の計算

論文:

```text
xi = argmin_l(m(l) > alpha)
```

に対応して:

```python
for l in range(1, H + 1):
    if magnitude[l - 1] > alpha:
        h_motion = l
        break
else:
    h_motion = H
```

とする。

その後:

```python
h_star = max(
    h_entropy,
    h_motion,
)
```

さらに:

```python
h_star = clamp(
    h_star,
    min_chunk_size,
    max_chunk_size,
)
```

する。

## 15.1 alpha は論文値を流用しない

論文の `alpha=3` は Cartesian action representation に依存するため使用禁止。

joint-space 用に calibration する。

---

# 16. alpha calibration

初期実装では config から値を与える。

その後、validation demonstration または recorded rollout を使って決める。

推奨手順:

1. dataset から `(q_current, future action chunk)` を多数取得。
2. 実装した `m(l)` を `l=1...H` で計算。
3. 各 `l` の magnitude 分布を可視化。
4. AAC に最低限実行させたい horizon を `h_ref` として決める。
5. `m(h_ref)` の分布を参考に `alpha` を設定。
6. 実 rollout で chunk size 分布を確認。

例として比較する:

```text
h_ref = 2
h_ref = 4
h_ref = 8
```

alpha はハードコードせず config 化する。

---

# 17. Adaptive horizon selector

pure function としてまとめる。

概念 API:

```python
result = select_adaptive_horizon(
    candidate_chunks_normalized,
    nominal_chunk_normalized,
    current_joint_state,
    action_stats,
    config,
)
```

返り値は int だけでなく diagnostic を含む object/dict とする。

例:

```python
{
    "h_star": int,
    "h_entropy": int,
    "h_motion": int,

    "step_entropy": Tensor[H],
    "mean_entropy": Tensor[H],
    "entropy_diff": Tensor[H-1],

    "motion_magnitude": Tensor[H],

    "candidate_std_mean": float,
}
```

この diagnostic は後の検証に必須。

---

# 18. 推論ループを固定 modulo 方式から state machine に変更

AAC では chunk length が毎回変わるため:

```python
if t % query_frequency == 0:
```

方式を使わない。

代わりに:

```text
current_chunk
chunk_index
remaining_steps
last_replan_t
```

を持つ。

## 18.1 推奨 state machine

```python
cached_chunk = None
chunk_index = 0
remaining_steps = 0

for t in range(max_timesteps):

    obs = get_observation()

    if remaining_steps == 0:

        # 1. preprocess current observation
        policy_input = preprocess(obs)

        # 2. deterministic ACT chunk
        nominal_chunk = policy.predict_chunk(
            policy_input,
            latent_sample=None,   # z=0
        )

        # 3. stochastic candidate chunks
        candidate_chunks = policy.sample_action_chunks(
            policy_input,
            num_samples=N,
        )

        # 4. adaptive horizon
        result = select_adaptive_horizon(
            candidate_chunks_normalized=candidate_chunks,
            nominal_chunk_normalized=nominal_chunk,
            current_joint_state=obs.qpos,
            action_stats=stats,
            config=aac_config,
        )

        h_star = result["h_star"]

        # 5. cache only the selected prefix
        cached_chunk = nominal_chunk[0, :h_star]
        chunk_index = 0
        remaining_steps = h_star

        log_replan_event(...)

    raw_action = cached_chunk[chunk_index]

    physical_action = post_process(raw_action)

    physical_action = existing_safety_filter(
        physical_action
    )

    send_joint_target(physical_action)

    chunk_index += 1
    remaining_steps -= 1
```

## 18.2 tactile の扱い

`remaining_steps > 0` の期間にも tactile data 自体は通常どおり取得・保存してよい。

ただし AAC の paper-equivalent mode では、chunk 実行中に tactile が変化しても**途中 replan は行わない**。

次の `remaining_steps == 0` で最新 tactile を policy に入力する。

将来、contact event による early replan を追加する場合は別機能として実装し、AAC と混同しない。

---

# 19. nominal chunk は z=0 を使用

初期実装では、N candidate の平均やランダム sample を robot に直接実行しない。

実行する trajectory は:

```text
従来 ACT inference と同じ z=0 prediction
```

とする。

candidate chunks は:

```text
h_star を決める uncertainty estimation 専用
```

とする。

この設計の利点:

- AAC OFF 時の既存 behavior を完全に維持しやすい。
- action trajectory の生成方法自体を変更しない。
- 性能差を「adaptive execution horizon」の効果として解釈しやすい。
- CVAE prior sample の1本を偶然 robot に実行するリスクを避けられる。

---

# 20. Temporal Ensembling との関係

upstream ACT の Temporal Ensembling は基本的に:

```text
毎 timestep 新しい chunk を prediction
+
過去 prediction と現在 timestep の action を ensemble
```

する方式である。

AAC 論文の方式は:

```text
1回 query
-> h_star step open-loop 実行
-> 再 query
```

である。

目的と query schedule が異なるため、Phase 1 では同時使用しない。

config validation:

```python
if adaptive_chunking.enabled and temporal_agg:
    raise ValueError(
        "AAC and temporal aggregation cannot be enabled "
        "simultaneously in phase-1 implementation."
    )
```

既存システムが Temporal Ensembling を常用している場合でも、削除はしない。

モードを明示的に分ける。

```text
fixed_chunk
temporal_ensemble
adaptive_entropy
```

将来 hybrid を試す場合は別 experiment とする。

---

# 21. Config 設計

既存 config mechanism に統合する。

新しい独立 config system を作らない。

概念例:

```yaml
adaptive_chunking:
  enabled: false

  num_samples: 20
  candidate_batch_size: 20

  covariance_eps: 1.0e-6

  min_chunk_size: 2
  max_chunk_size: null   # null -> H

  motion_alpha: null     # calibration 後に設定

  entropy_groups:
    - name: left_arm
      indices: [...]
      weight: 1.0
    - name: right_arm
      indices: [...]
      weight: 1.0

  motion_groups:
    - name: left_arm
      indices: [...]
      weight: 1.0
    - name: right_arm
      indices: [...]
      weight: 1.0

  use_motion_constraint: true

  log_diagnostics: true
```

## 21.1 最初の安全な default

既存挙動を変えないため:

```text
adaptive_chunking.enabled = false
```

を必須 default とする。

---

# 22. action normalization の確認

実装前に必ず以下を追跡する。

```text
dataset raw action
    ->
normalization
    ->
training target
    ->
model output
    ->
post_process
    ->
robot target joint angle
```

Action Entropy は原則:

```text
post_process 前
```

Minimum Action Magnitude は:

```text
model action-normalized space
```

で計算するのを第一候補とする。

ただし current qpos を同じ normalization へ写像する際は:

```text
qpos_mean / qpos_std
```

ではなく、**action と同じ物理量・ordering なら action_mean / action_std を使用**する。

理由:

```text
qpos normalization
```

と:

```text
action normalization
```

は dataset statistics が異なる可能性があるため。

---

# 23. 触覚導入版への適用ルール

触覚変更を壊さないため、以下を守る。

## 23.1 model signature を upstream に戻さない

現在の model が例えば:

```python
model(
    qpos,
    image,
    tactile,
    ...
)
```

なら、AAC のために upstream の:

```python
model(qpos, image, env_state)
```

へ戻してはいけない。

現在の signature に:

```python
latent_sample=None
```

を最小限追加する。

## 23.2 tactile branch は candidate 間で共有条件

各 candidate は同じ tactile input を受ける。

```text
candidate 1: tactile_t + z1
candidate 2: tactile_t + z2
...
candidate N: tactile_t + zN
```

## 23.3 tactile normalization を二重適用しない

candidate batch を作る位置を確認し、

- preprocess 前に repeat
- preprocess 後に repeat

のどちらか一方に統一する。

既存 policy が tactile preprocess を内部で行うなら、外側で再 normalization しない。

## 23.4 history buffer を破壊しない

tactile/image history を stateful buffer で管理している場合、candidate sampling の N forward が N timestep の観測追加として扱われないようにする。

重要:

```text
candidate sampling = 同一 timestep の複数 inference
```

であり:

```text
N timestep 進んだ
```

ではない。

stateful encoder / history buffer がある場合は特に確認する。

---

# 24. 数値安定性

以下を実装する。

## 24.1 finite check

```python
assert torch.isfinite(candidate_chunks).all()
assert torch.isfinite(step_entropy).all()
assert torch.isfinite(mean_entropy).all()
```

production では assert ではなく fallback も用意する。

## 24.2 entropy failure fallback

entropy 計算に失敗した場合:

```text
fallback_h = configured safe fixed chunk length
```

を使用する。

robot を停止する設計が既存 safety policy として適切なら、それに合わせる。

silent に NaN の `h_star` を使ってはいけない。

## 24.3 covariance

`torch.det()` を直接使用せず:

```python
torch.linalg.slogdet()
```

を使用する。

---

# 25. CVAE latent collapse の診断

ACT の latent が十分使われていない場合:

```text
z_i を変えても candidate chunk がほぼ同じ
```

可能性がある。

AAC 実装後、必ず:

```text
candidate_std_mean
candidate_std_per_timestep
candidate_std_per_joint
```

をログする。

例えば:

```python
candidate_std = candidate_chunks.std(dim=0)
```

を計算する。

以下の場合は warning:

```text
candidate_std_mean < threshold
```

この場合、AAC 実装バグとは限らず、CVAE latent の posterior collapse / weak latent usage の可能性がある。

**この問題を解決するために勝手に dropout を ON にしない。**

まず model behavior を診断する。

---

# 26. Logging

replan event ごとに最低限以下を保存する。

```text
episode_id
timestep
h_star
h_entropy
h_motion

step_entropy[H]
mean_entropy[H]
entropy_diff[H-1]

motion_magnitude[H]

candidate_std_mean
candidate_std_per_timestep

N
covariance_eps
motion_alpha

policy inference latency
candidate sampling latency
AAC calculation latency
total replan latency
```

可能なら:

```text
nominal action chunk
candidate mean
candidate std
current qpos
```

も保存する。

raw tactile 全量は巨大になる可能性があるため、既存 dataset/logger の方針に従う。

---

# 27. 可視化

offline で最低限以下を plot できるようにする。

## Plot 1

```text
x: future timestep
y: step entropy E[k]
```

## Plot 2

```text
x: chunk length h
y: mean entropy E_bar(h)
```

最大差分点を marker 表示。

## Plot 3

```text
x: chunk length l
y: joint motion magnitude m(l)
```

`alpha` crossing を表示。

## Plot 4

episode 全体:

```text
x: control timestep
y: selected h_star
```

## Plot 5

```text
x: control timestep
y: candidate std
```

これにより「触覚接触やタスクの難しい局面で h_star が短くなるか」を後から確認できる。

ただし tactile と entropy の因果関係を自動的に仮定しない。

---

# 28. Unit Test

AAC utility に model 非依存の test を作る。

## 28.1 Gaussian entropy

### Test A: identical samples

ほぼ同一 sample では entropy が低いこと。

### Test B: larger variance

分散を大きくした sample の entropy が増えること。

### Test C: finite

regularization により singular covariance でも finite な値を返すこと。

### Test D: group

左右 group の entropy sum が期待通りになること。

---

# 29. h_entropy test

人工的な:

```text
step_entropy
```

を用意し、最大 jump が既知の位置になるようにする。

期待する:

```text
argmax(mean_entropy[h+1] - mean_entropy[h])
```

の off-by-one を test する。

境界:

```text
h=1
h=H-1
```

も test。

---

# 30. h_motion test

人工的な joint trajectory で:

```text
m(1) < alpha
m(2) < alpha
m(3) > alpha
```

なら:

```text
h_motion == 3
```

を確認。

どの timestep でも alpha を超えなければ:

```text
h_motion == H
```

とする。

---

# 31. Model compatibility test

既存 checkpoint をロードし:

```text
adaptive_chunking.enabled = false
```

のとき、変更前の model と同じ入力に対して同じ `z=0` prediction を返すこと。

許容誤差:

```python
torch.testing.assert_close(...)
```

で確認する。

---

# 32. Training regression test

AAC は inference-only のため、同じ random seed / batch を用いて:

```text
training loss
l1 loss
KL loss
```

が変更前と同一であることを確認する。

少なくとも1 batch の regression test を行う。

---

# 33. Candidate sampling test

同一 observation で:

```text
sample_action_chunks(..., N)
```

を呼び:

```text
shape == [N, H, D_action]
```

を確認する。

さらに:

```text
z が異なる
candidate output が完全 identical ではない
```

ことを確認する。

ただし latent collapse がある model では後者が成立しない可能性があるため、失敗時は model の latent usage を診断する。

---

# 34. Tactile regression test

触覚入力ありの既存 inference を1ケース保存し:

```text
AAC OFF
```

で同じ output が得られること。

candidate sampling 時にも tactile shape / batch dimension が正しいことを test する。

history encoder がある場合は:

```text
candidate sampling 前後で history pointer / buffer length が変化しない
```

ことも確認する。

---

# 35. Offline validation

real robot でいきなり有効化しない。

recorded observation または validation trajectory に対し:

```text
nominal z=0 chunk
N candidate chunks
step entropy
mean entropy
h_entropy
h_motion
h_star
```

を計算する。

確認項目:

- NaN / Inf がない。
- `h_star` が常に同じ値に collapse していない。
- `h_star` が `[min_chunk_size, max_chunk_size]` に収まる。
- latency が許容範囲。
- candidate variance がゼロでない。
- left/right group の index が正しい。
- qpos -> action ordering mapping が正しい。

---

# 36. Shadow mode

real robot で最初に行うのは AAC execution ではなく shadow mode とする。

shadow mode:

```text
実際の robot:
    既存 fixed / temporal behavior をそのまま実行

並行して:
    AAC candidate sampling
    entropy
    h_star
    diagnostics
```

だけを計算・保存する。

目的:

- latency 測定
- h_star 分布確認
- contact 前後の挙動確認
- candidate variance 確認
- tactile branch に副作用がないことの確認

---

# 37. Real robot 段階導入

Shadow mode が正常なら:

## Step 1

安全な task / low speed で:

```text
max_chunk_size
```

を小さめに設定。

## Step 2

既存 safety filter / joint limit / velocity limit を通す。

AAC が生成するのは chunk length のみであり、safety layer を bypass してはいけない。

## Step 3

episode ごとに:

```text
selected h_star
trajectory
joint error
contact/tactile
latency
```

を確認。

## Step 4

問題がなければ `max_chunk_size` を training horizon 側へ広げる。

---

# 38. Experiment matrix

最低限以下を比較する。

```text
A. Existing baseline
B. Fixed chunk execution
C. Adaptive entropy only
D. Adaptive entropy + joint magnitude
```

Temporal Ensembling を既存 baseline として使用している場合:

```text
E. Existing ACT Temporal Ensemble
```

も別条件として保持する。

AAC と Temporal Ensemble を同じ条件に混ぜない。

---

# 39. N の ablation

以下を測る。

```text
N = 5
N = 10
N = 20
```

記録:

```text
success rate
replan latency
GPU memory
h_star distribution
candidate variance
```

joint group が7次元程度なら、covariance の観点では N=10 以上を優先。

最終 default は実測で決める。

---

# 40. alpha の ablation

calibration した中心値の周辺で:

```text
0.5 x alpha
1.0 x alpha
1.5 x alpha
2.0 x alpha
```

等を比較する。

観察:

```text
平均 h_star
replan frequency
jerk
task success
contact phase behavior
```

---

# 41. Performance optimization

正しい動作確認後のみ行う。

優先順位:

1. candidate batch inference
2. candidate micro-batch
3. AMP / inference mode の確認
4. observation encoder feature cache
5. tactile encoder feature cache
6. decoder-only repeated latent sampling

ただし feature cache は architecture をよく確認する。

observation-dependent layer が decoder 内に残っている場合、誤って shared feature として cache しない。

---

# 42. 推奨ファイル構成

実際の repo 構成に合わせるが、責務は分離する。

例:

```text
<existing model file>
    optional latent_sample support

<existing policy wrapper>
    predict nominal chunk
    sample N chunks

adaptive_chunking.py
    entropy calculation
    joint magnitude
    horizon selection

<existing inference/rollout file>
    adaptive execution state machine

<existing config>
    AAC parameters

tests/
    test_adaptive_chunking.py
    test_act_sampling.py
```

---

# 43. 推奨関数 API

例:

```python
def gaussian_differential_entropy(
    samples: torch.Tensor,   # [N, D]
    eps: float,
) -> torch.Tensor:
    ...
```

```python
def compute_joint_action_entropy(
    candidate_chunks: torch.Tensor,  # [N, H, D]
    groups,
    eps: float,
) -> torch.Tensor:                   # [H]
    ...
```

```python
def compute_mean_entropy(
    step_entropy: torch.Tensor,       # [H]
) -> torch.Tensor:                    # [H]
    ...
```

```python
def select_entropy_horizon(
    mean_entropy: torch.Tensor,
    min_chunk_size: int,
    max_chunk_size: int,
) -> int:
    ...
```

```python
def compute_joint_motion_magnitude(
    nominal_chunk_normalized: torch.Tensor,  # [H, D]
    current_action_reference_normalized: torch.Tensor,  # [D]
    groups,
) -> torch.Tensor:                            # [H]
    ...
```

```python
def select_motion_horizon(
    magnitude: torch.Tensor,
    alpha: float,
) -> int:
    ...
```

```python
def select_adaptive_horizon(...):
    ...
```

---

# 44. 推奨 policy API

既存 interface を壊さない形を優先する。

例:

```python
@torch.inference_mode()
def predict_chunk(
    self,
    ...existing_observation_inputs,
    latent_sample=None,
):
    ...
```

```python
@torch.inference_mode()
def sample_action_chunks(
    self,
    ...existing_observation_inputs,
    num_samples: int,
    candidate_batch_size: int | None = None,
):
    ...
```

既存 `__call__()` は従来 behavior を保持してよい。

---

# 45. 実装時の重要な禁止事項

AGENT は以下を避けること。

- upstream の `state_dim=14` を無条件に持ち込む。
- tactile を無視して upstream forward signature に戻す。
- action index を ALOHA upstream と同じと仮定する。
- `alpha=3` をそのまま使う。
- entropy を physical joint radians の raw scale だけで計算する。
- covariance determinant に `torch.det()` を直接使う。
- N 回 policy を呼ぶことで stateful history buffer を N 回更新する。
- candidate のうちランダムな1本を robot に実行する。
- AAC ON なのに既存 `t % query_frequency` を残す。
- Temporal Ensembling と AAC を説明なしで同時使用する。
- existing safety filter を bypass する。
- 旧 checkpoint に新しい learnable parameter を要求する。
- AAC のために training pipeline を不必要に変更する。

---

# 46. 実装順序

## PR / Commit 1: Code mapping

変更なし、調査のみ。

成果:

```text
AAC_CODEMAP.md
```

---

## PR / Commit 2: latent injection

- inference forward に `latent_sample=None`
- default は `z=0`
- checkpoint compatibility test

この時点では rollout behavior を変えない。

---

## PR / Commit 3: candidate sampler

- N latent sampling
- observation repeat
- tactile-safe batching
- output shape test
- latency logging

まだ robot execution を変えない。

---

## PR / Commit 4: AAC pure utilities

- entropy
- cumulative mean
- max differential point
- joint magnitude
- h_star
- unit tests

robot/model から独立。

---

## PR / Commit 5: shadow mode

既存 execution はそのまま。

parallel に:

```text
candidate sampling
entropy
h_star
logging
```

だけ実行。

---

## PR / Commit 6: adaptive execution

固定 modulo query を adaptive state machine に変更。

AAC config ON の場合のみ有効。

AAC OFF は既存 behavior。

---

## PR / Commit 7: offline analysis / plots

- h_star
- entropy
- motion magnitude
- latency
- candidate variance

を可視化。

---

## PR / Commit 8: optimization

必要な場合のみ:

- micro-batching
- encoder feature caching
- latency optimization

---

# 47. Acceptance Criteria

実装完了と判断する最低条件。

## Compatibility

- [ ] 既存 checkpoint が変更なしでロードできる。
- [ ] `adaptive_chunking.enabled=false` で従来推論結果が一致する。
- [ ] training loss path が変更されていない。
- [ ] tactile input path が変更前と同じ意味を保つ。

## Sampling

- [ ] 同一 observation から `[N,H,D]` candidate chunks を生成できる。
- [ ] candidate 間で image/qpos/tactile は同一。
- [ ] candidate 間の stochasticity は CVAE latent から生じる。
- [ ] history buffer に副作用がない。

## Entropy

- [ ] entropy が normalized joint action 上で計算される。
- [ ] joint groups が config で明示される。
- [ ] covariance が regularize される。
- [ ] `slogdet` を使用する。
- [ ] NaN / Inf に fallback がある。

## Joint magnitude

- [ ] Cartesian magnitude を使用していない。
- [ ] current joint state と future target joint angle の displacement を使用する。
- [ ] action ordering と qpos ordering の mapping が確認済み。
- [ ] `alpha` が config 化される。
- [ ] 論文の `alpha=3` を流用していない。

## Execution

- [ ] `h_star = max(h_entropy, h_motion)` を使用する。
- [ ] nominal `z=0` chunk の先頭 `h_star` のみを実行する。
- [ ] `h_star` 後に最新 image/qpos/tactile で再計画する。
- [ ] AAC mode では固定 `t % query_frequency` に依存しない。
- [ ] Phase 1 では Temporal Ensembling と排他的。

## Validation

- [ ] unit tests が通る。
- [ ] offline validation が通る。
- [ ] shadow mode で動作確認済み。
- [ ] latency と GPU memory を測定済み。
- [ ] `h_star` distribution を確認済み。
- [ ] candidate variance を確認済み。

---

# 48. 最初に試す推奨パラメータ

コード mapping 完了後の初期値候補:

```text
training horizon H:
    既存値を変更しない

adaptive_chunking.enabled:
    false by default

num_samples N:
    20

candidate_batch_size:
    GPU memory に余裕があれば20
    OOMなら5または10

covariance_eps:
    1e-6

min_chunk_size:
    2

max_chunk_size:
    H

entropy:
    normalized action space

entropy groups:
    left/right arm など実際の joint structure で分割

executed chunk:
    z=0 nominal prediction

motion magnitude:
    normalized joint displacement

motion_alpha:
    dataset / shadow-mode で calibration

temporal aggregation:
    AAC 有効時は OFF
```

N=20 は論文の設定を出発点にするが、ACT の CVAE latent sampling と diffusion/flow sampling は同一ではないため、N は最終的に実測で決める。

---

# 49. 研究上の注意

AAC 論文では diffusion / flow-matching action head の stochastic sampling から action distribution を得る。

ACT では CVAE latent:

```text
z ~ N(0,I)
```

を変化させて action distribution を近似する。

したがって:

```text
diffusion sampling uncertainty
```

と:

```text
ACT latent-conditioned action diversity
```

は厳密に同じ意味ではない。

本実装では Action Entropy を:

> ACT の CVAE prior latent に対する action prediction のばらつき

として扱う。

この違いは実験・論文・発表で明示すること。

特に candidate variance が小さい場合は、「policy が確信している」と即断せず、latent collapse の可能性を検討する。

---

# 50. 最終的に AGENT が行う作業

1. ローカル repo を調査し `AAC_CODEMAP.md` を作る。
2. action schema と tactile data flow を確定する。
3. CVAE inference に optional latent injection を追加する。
4. `z=0` nominal prediction の完全互換性を test する。
5. N candidate sampling を追加する。
6. tactile/history に副作用がないことを test する。
7. independent AAC utility module を実装する。
8. joint-group Gaussian entropy を実装する。
9. joint-space minimum motion constraint を実装する。
10. offline log で `alpha` を calibration する。
11. shadow mode を実装する。
12. latency / candidate variance / h_star を確認する。
13. adaptive execution state machine を有効化する。
14. Temporal Ensembling とは排他的に評価する。
15. fixed chunk / AAC / existing ACT baseline を比較する。
16. 必要な場合だけ encoder caching 等の最適化を行う。

---

# 51. AGENT 向け最終指示

この計画を実装するとき、upstream ACT の具体的なファイル名・14次元 action・ALOHA の joint ordering を現在の repository に無条件で適用してはいけない。

最初に**現在の改変版 repository の実装を読んで data flow を確定**し、その結果を本計画の abstract component:

```text
policy wrapper
CVAE latent
observation preprocessing
tactile encoder
action normalization
rollout loop
robot command
```

へ対応付けること。

不明な action dimension や joint ordering を推測して実装を続行せず、コード・dataset metadata・normalization stats・robot command の接続を追って確定すること。

最優先の設計原則は:

> **既存の触覚対応 ACT の学習済み policy と nominal action prediction を壊さず、推論時に「その chunk を何 step 信用して実行するか」だけを Action Entropy で適応化する。**

である。
