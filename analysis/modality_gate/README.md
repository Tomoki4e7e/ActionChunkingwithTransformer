# Which modality matters for which output, and when — stage 1 pre-check (no ACT training)

Written 2026-12-23 07:20 JST, BEFORE any model in this folder was fitted. Nothing below is changed after the run; deviations are
listed at the end under "Deviations" with the reason.

## Question
Can the weight each output (left arm, right arm, left gripper, right gripper) puts on each modality (image, joints, torque, left touch,
right touch) be learned from the demonstrations alone, without stage labels, contact events or gripper-timing rules, so that it
changes with the stage of the task (reach, grasp, dressing) in the same way on unseen demonstrations? Only if it does is it built
into ACT (stage 2).

## Data (fixed)
- Fit: the 100 `train` demonstrations of `dataset/prepro_data/sock_regrasping_dataset_v4_rgb` only. 5 episode-wise folds within
  them (fixed by seed 0 permutation of the episode index) for calibration and for choosing the cost of method G.
- Evaluation only: the 40 `test` + `eval` demonstrations, reported as "held-out normal" (28) and "held-out regrasp" (the 12 of
  `analysis/regrasp_folds/folds.json`), and the robot logs of `analysis/miss_regrasp_eval/rollout.py scenes()` (25 real first-grasp
  misses; 45 firm first grasps as `ctrl`, and the same 45 with the touch of the hand replaced by the empty-close pattern as `miss`).
- Seeds 0, 1, 2 (network initialisation and minibatch order; the folds stay the same).

## Inputs per modality (frame t, 10 Hz)
- image: frozen ④ (`log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt`) projected feature map,
  mean+max pooled (1024) and spatial-softmax x/y per channel (T = 1, 1024).
- joints: the 18 angle channels (both arms, both gripper widths).
- torque: the 18 external-torque channels.
- left touch / right touch: the 90 taxel channels of that hand minus the mean of the first 5 frames of the episode (sensor zeroing).
- Every modality gets its value at t and its change over the last 3 steps (t - t-3). Z-scored with train statistics.
- No stage label, contact event, gripper-timing rule or garment-specific quantity enters any model.

## Outputs (four groups)
Horizons h = 5, 10, 20, 40 steps (0.5–4 s); past the episode end the last frame is used.
- left arm / right arm: change of the 7 joint angles from t to t+h (not the absolute target, so joints-only cannot win by copying
  the pose), z-scored. Gaussian likelihood with a predicted variance per output.
- left gripper / right gripper: closed (width < 25 mm) at t+h, Bernoulli likelihood (the class imbalance is handled by the
  likelihood; transition frames are reported separately).

## Methods
- P (main), precision weighting: one small predictor per modality (MLP 2x256), each giving for every group the mean and variance
  (arms) or the probability (grippers). Calibration on out-of-fold episodes: a variance scale per modality x arm group, a temperature
  per modality x gripper group. Test prediction = average of the 5 fold models. Fusion per group and frame with normalised weights
  w_m ∝ 1 / (geometric mean of the calibrated variances of that group) for arms and w_m ∝ 1 / mean p(1-p) for grippers; fused mean =
  sum w_m mu_m, fused logit = sum w_m logit_m (normalised weights: errors are correlated across modalities, precisions are not
  multiplied as if independent); fused arm variance = variance of the weighted mixture.
- G (comparison), stochastic gates: per-modality encoders (2x256 -> 128), a gate network on a 16-d summary of every modality gives a
  hard-concrete gate z in [0, 1] per group x modality and frame; each group head reads sum_m z_gm e_m; cost lambda x expected number of
  open gates. lambda from {0.003, 0.01, 0.03, 0.1, 0.3}: the largest whose out-of-fold loss is within one standard error (over folds)
  of the best. Weight of a modality = deterministic test gate, normalised over the modalities of the group. Known leak: the gate
  network sees every modality, so a gate value can carry a little information about a modality whose gate is closed.
- References: plain concatenation (one MLP 2x512 on all inputs); equal weights (P's predictors, w = 1/5); hand split (arms from image
  + joints + torque, grippers from all five, each a concatenation MLP); joints-only (P's joints predictor) and each modality alone.
- All: AdamW lr 1e-3, weight decay 1e-4, batch 512, 40 epochs, test prediction = average of the 5 fold models.

## Evaluation stages (evaluation only, never an input)
Per hand, from `analysis/reaim_diagnosis/diagnose.py closes()` (touch 0.8–2.3 s after a close): `open` (width >= 25 mm and more than
1 s from a close or open event), `transition` (within 1 s of a close or open event of that hand), `firm` (closed, close labelled
grasp), `other` (closed, empty / light / no-touch close). The stage of a group is the stage of its own hand.

## Pass criteria (each method separately, on the 40 held-out demonstrations, 3 seeds)
1. Stage-dependent weights. For each group, eta^2 = share of the variance of the weight vector w_g(t) (summed over modalities)
   explained by the stage. Null: the stage sequence of each episode circularly shifted by a random offset in [0.2 T, 0.8 T], 500
   draws (keeps the autocorrelation). A group passes when the observed eta^2 (mean over seeds) exceeds the 95th percentile of the
   null. Criterion 1 passes when at least 3 of the 4 groups pass, both gripper groups among them, AND the arm and the gripper of the
   same hand use different weights (mean over frames of sum_m |w_arm,m - w_grip,m| > 0.1 for both hands).
2. Consistent across seeds. For every group x modality whose weight has sd > 0.02 over frames, the Pearson r of w(t) over held-out
   frames between two seeds; criterion 2 passes when the median of these r is >= 0.7 for each of the 3 seed pairs.
3. Swap test (2000 held-out frames, seed 0..2 averaged). Replace one modality's input by the one of a random frame of another
   held-out episode; effect = change of the fused output of the group (arms: RMS change of the mean in z units; grippers: mean
   |change of p|). Passes when (a) over the 20 group x modality pairs, Spearman(mean weight, mean effect) >= 0.6, and (b) in at least
   70 % of the pairs whose weight has sd > 0.05, Spearman over frames of (weight, effect) > 0.1.
4. Not worse than plain concatenation (held-out normal, 3-seed mean): arm RMSE (mean over h = 10, 20, both arms, in degrees) <= 1.05
   x concatenation, and gripper balanced accuracy on transition frames (state at t+h differs from t, h = 10, 20; both hands) >=
   concatenation - 0.03.
A method goes to stage 2 only if it passes 1–4. If both pass, P is chosen (fixed in advance: simpler, no leak); if neither passes,
nothing is trained.

## Also reported (no pass/fail)
- Prediction error of every method and reference: arm RMSE per h, gripper log loss, balanced accuracy on transition frames;
  gain of each modality alone over joints-only.
- Robot scenes, 6–15 steps after the close (recorded image, angles and torque; touch of the hand as in rollout.py): the weight of the
  gripper group on its own touch, P(open at t+10 / t+20) for miss vs ctrl (AUC) and for the real misses.
- Calibration after a miss: on the held-out regrasp demonstrations, mean standardised squared arm residual and gripper Brier in the
  3 s after a non-grasp close vs all other frames.
- Gate / weight time courses on example held-out demonstrations (figure).

## Files
- `features.py` frozen ④ image features and the per-frame inputs -> `cache/` (removable, about 0.4 GB)
- `stage1.py` fits all methods, writes `out/` (metrics, weights, criteria, figures)

## Deviations and notes after the run (2026-12-23 08:00 JST; the criteria above were not changed)
- G: the one-standard-error rule chose lambda = 0.3, the largest value of the grid. With it the gates of three groups are constant
  (all equal or all closed), so the weights carry no information; with smaller lambda the out-of-fold loss is 9-15 (overconfident
  variances after 40 epochs). A finer or larger grid was not tried (it would be a change after seeing the result).
- G criterion 1 prints eta^2 > 1 for constant weights (0 / 0 numerically); it is a failure either way (no variation).
- P passes 1-4; criterion 3(b) exactly at the limit (14 of 20 pairs).
- Results: out/results.md (all tables), out/*_weights_example.png.

# Stage 1b: P+ — reliability updated by how well each expert predicts the other senses (EXPLORATORY)
Written 2026-12-23 07:40 JST before P+ or its control was fitted. Exploratory: the robot miss scenes and the held-out demos used
below were already looked at in stage 1 (and in earlier work), so a pass here is weaker evidence than stage 1.

## Why P gives the touch little weight after a miss (out/why_low_touch.txt, looked at before writing this section)
In the miss scenes the image, joints and torque experts predict "stays closed" with p(open at t+20) ≈ 0.005 (precision 135–215), the
touch experts are unsure (p ≈ 0.35–0.65, precision 5–11), so the touch weight is 0.01–0.03. The certainty does not come from the
gripper width: a joints expert without the width channels is still certain (p 0.002). The training data explain it: 203 firm closes
of which 2 reopen within 2 s, and 3 non-grasp closes; "a hand that has just closed stays closed" is almost always right.

## Methods
- P+ : P plus, in every expert m, heads that predict compact signals of every other modality n (image: 16 PCA components of the
  image features; joints: 18 angles; torque: 18 channels; each touch: 8 PCA components of the zeroed taxels; PCA / z-scoring on
  the 100 training demos), at t (from t) and at t+5 (from t), Gaussian with predicted variance. Surprise of m about n at frame t:
  u_mn,now = log mean z^2 of its prediction of n at t, u_mn,ahead = log mean z^2 of its prediction made at t-5 for t (both available
  online). Reliability update, per expert x output group: log variance (arms) or log temperature (grippers) + sum_n a_mgn,k * (u_mn,k
  - mean_oof), a >= 0 (more surprise can only make an expert less certain); a, the variance scales and temperatures fitted jointly
  on the out-of-fold predictions of the 100 demos (5 folds, likelihood). Fusion as in P. No stage label, contact label, gripper rule
  or hand-set trigger.
- Pw (control): P with the gripper loss of the transition frames (state at t+h differs from t) weighted up to balance them, per hand
  and horizon (factor n_other / n_transition, at most 20).
- 3 seeds, same folds, epochs and optimiser as stage 1.

## Criteria (each of P+ and Pw)
1. Stage-1 criteria 1-4 still pass (same definitions, same thresholds).
2. Synthetic misses (45): the gripper of the hand predicts open (p(open at t+20) > 0.5, mean over k = 6..15) in at least 26/45
   (median over seeds; P: 0/45, left-touch-only expert 31/45).
3. Firm controls (45): open predicted in at most 5/45 (median over seeds).
4. No jump in opening predictions during dressing on the 28 held-out normal demos: share of frames in the `firm` stage whose hand
   does NOT open within the next 2 s but whose p(open at t+20) > 0.5 is at most P's share + 0.02 (3-seed mean).
Also reported: real misses (25), the a coefficients, weights in miss scenes.
If P+ or Pw passes 1-4, ⑫ is built from it (P+ if both pass). If neither passes, ⑫ is not trained.

## Stage 1b result (2026-12-23, out/pplus_results.md)
Neither passes: synthetic misses open 0/45 for P+ and for Pw (needs >= 26/45); P+ also fails stage-1 criterion 3 (swap). The
fitted surprise coefficients of the image / joints / torque experts on the touch are small (0.00-0.06; on the image and torque
much larger), because in the training demos a surprise about the touch almost never comes with a wrong gripper prediction (3
non-grasp closes). Per the rule above, ⑫ is not trained.

# Stage 2: ⑬ hand split in ACT (src/modality_split_act.py), written 07:45 JST before its evaluation
⑫ is not trained (stage 1b). ⑬ = ④ with the touch kept from the arm outputs (encoder attention mask + second decoder pass), same
settings and seed, one run. Compared with ④ and ⑥ (⑥'s saved results; its checkpoint is not needed) by compare_m13.py:
torque-corrected rollout (synthetic misses: opens, backs off, nearer; firm controls: wrong opens; discrimination; real misses),
two-hand arm error on held-out demos (⑥ 5.61°), right-arm following on the real starts (⑥ 0.99), the plan direction after an
empty close (diagnose.py regrasp), gripper errors by phase. No pass/fail: ⑬ is the reference for "touch for the grippers only".
Expectation stated beforehand: opening on synthetic misses close to ④ (45/45), arm error and following between ④ and ⑥, no
re-aim after a miss (data-limited).

# Rerun after finding an input mismatch (2026-12-23 11:00 JST; criteria above unchanged, raw-touch results kept in out/)
④ sees the touch through the empty-close pattern removal (src/tactile_empty_pattern.py, log/tactile_empty_pattern/both.npz):
x' = x - (x.u - c) u per gripper, applied to the raw 216-d states before anything else (in ④: before the normalisation statistics
and the tactile augmentation, in training, the offline evaluators and on the robot). Stages 1 and 1b above used the raw touch, so
the touch experts saw an empty close as an unfamiliar contact while ④ sees "closed, no touch". Rerun with EMPTY_XFORM=1 (same
function, same file, applied to the raw states before the episode zeroing and z-scoring): out_xform/. The pattern was fitted on
real runs up to 2026-12-14 without binary-gripper runs and on the training demos; the evaluation runs (off16kbin*, binary gripper,
from 2026-12-15) are not in it. Note: the synthetic misses are baseline + k·u, so after the transform their touch equals the
baseline exactly (as ④ sees them); real misses are only approximately cleaned.
All variants (P, G, concatenation, hand split, each modality alone, P+, Pw) are refitted; open_counts.py reports the opening on
synthetic misses / firm controls (45) and real misses (25) at k = 10 steps after the close and as the mean over k = 6..15.
Result of the rerun: P, P+, Pw pass stage-1 criteria 1-4 again; synthetic misses open 0-1/45 (needs >= 26/45), so ⑫ is not
trained. Concatenation 0/45 (raw and transformed, also with the image frozen at the close and with 30 % proprio dropout,
concat_pdrop.txt); touch-only experts 30-31/45. Neither the missing transform nor the per-modality fusion explains the 0/45.

# Why does the pre-check not reproduce ④'s opening? (EXPLORATORY, written 11:20 JST before running)
The concatenation predictor opens on 0/45 synthetic misses, ④ on 45/45 in the closed-loop rollout, so the pre-check readout may
not say what an ACT would do. Steps (evaluation and small predictors only, no ACT training), scenes and inputs as open_counts.py
(touch through the empty-pattern removal; recorded image, and image frozen at the close):
1. ④ itself with the pre-check readout (m4_readout.py): one plan per frame at k = 3 and k = 10 after the close, no temporal
   ensembling, no closed loop. Open = commanded width of the hand > 0.035 m (BinaryGrippers.open_above) at chunk step 20, and
   anywhere in the 50-step chunk.
2. Concatenation and P with ④'s kind of criterion, as far as they allow: open predicted (p > 0.5) at any horizon (0.5-4 s) at any
   frame k = 0..15 (the recorded window is 1.6 s; ④'s rollout looks 10 s).
3. Only if ④ opens in 1: change the concatenation predictor one step at a time towards ④: (a) output the 50-step gripper width
   chunk with ④'s L1 loss; (b) add ④'s augmentations that apply to frozen features (tactile offset augmentation, proprio
   dropout 0.3). Report which change makes it open.
4. Earlier vs later numbers: stage-1 tables count the mean of p over k = 6..15 per scene and seed; open_counts.py reports the
   median over seeds, at k = 10 and as the mean over k = 6..15.
Result (11:20 JST; out_xform/m4_readout.txt, step23.txt):
- ④ single plan: open at chunk step 20 in 0-1/45 misses, but somewhere in the chunk in 39-44/45 (firm 0-1/45, real 12-22/25); the
  opening is a short pulse at chunk step 0 (median 3 steps, 4.5 cm). The pre-check readout (closed at t+20) cannot see it.
- Step 2 (any horizon, any frame, image frozen at the close): concatenation opens 34-38/45 misses (firm 6-7/45, real 24/25);
  hand split 35-37/45 (firm 18-20/45); P 0/45, P+ 2-5/45, Pw 0-2/45. With ④'s kind of readout the per-modality fusion is what
  suppresses the opening, not the input or the features.
- Step 3: the concatenation predictor with ④'s output (50-step width chunk, L1) opens as a pulse at chunk step 0 like ④ (k = 3,
  frozen image: 20-35/45 misses, firm 1/45); ④'s feature-level augmentations do not add to it.
- Earlier vs later numbers: stage-1 tables count the per-scene mean of p over k = 6..15 per seed (P real 1/0/1, left-touch-only
  firm 6/5/5); open_counts.py at k = 10, median over seeds (P real 3, left-touch-only firm 8; its k = 6..15 column gives 1 and 5).
  Time point, not seeds or threshold.

## ⑬ result (11:45 JST, out/compare_m13.txt; one seed)
Synthetic misses open 38/45 (④ 45, ⑥ 21), firm wrong opens 1/45, real misses open 25/25; two-hand arm error on held-out demos
4.19° (test split 4.00°; ④ 7.01°, ⑥ 5.61°), right-arm following on real starts 1.07 (④ 0.71, ⑥ 0.99); no re-aim after a miss
(real back & nearer 1/25; plan cos after an empty close 0.24 vs ④ 0.28).

# ⑫b: learned modality weighting for the ARM outputs only (src/modality_weight_act.py), written 12:00 JST before any run
Why: the owner wants the stage-wise emphasis learned from the demos; ⑬ fixes it by hand. The pre-checks showed that mixing
per-modality predictions removes the opening after a miss, so the gripper outputs stay on ④'s joint path.
Design:
- Gripper (and every non-arm) output: ④'s network and path unchanged (all tokens, normal encoder and decoder).
- Arm outputs (channels 0-6, 9-15): five per-modality branches (image, joints, torque, left touch, right touch). New tokens for
  joints (18), torque (18), left touch (90), right touch (90); the image tokens and the CVAE latent are shared. A second encoder
  pass (same weights) with a block mask keeps every modality to itself (all may read the latent; the latent reads only itself);
  five decoder passes (same weights, a learned branch embedding added to the queries), each reading the latent + one modality.
  A new head gives mean and log variance of the 14 arm channels per chunk step. Weight of branch m for arm g and sample =
  softmax_m(- mean log variance over that arm's channels and the chunk), gradient stopped; fused arm mean = sum_m w mu_m.
- Loss: ④'s L1 over the whole output (fused arm channels included) + KL + 0.1 x mean Gaussian NLL of every branch on the arm
  channels (fixed before training). Proprio dropout 0.3 acts on ④'s path only (each branch sees one modality, so no shortcut
  inside a branch). No stage labels, gripper timing, contact rules; no out-of-fold calibration inside ACT (stage-1 check
  nocal_check.py: uncalibrated weights still passed criteria 1-2).
- ④'s settings, 100 demos, seed 0, from scratch, 16001 epochs; saves only epoch 16000, last and best.
Criteria (one seed: weak evidence):
1. Synthetic misses open >= 38/45 (⑬) and firm wrong opens <= 2/45 (torque-corrected rollout, plain config).
2. Two-hand arm error on the test split <= 4.30° (⑬ 4.00° + 0.3°).
3. Right-arm following on the real starts within 0.9-1.1.
4. Arm weights shift by stage on the 40 held-out demos beyond the circular-shift null (stage-1 criterion 1 for the two arm
   groups, every 3rd frame), reported with a swap test (replace one modality of a frame by another episode's: change of the
   fused arm plan vs weight).
Comparison: ⑬ (hand-fixed), ④, ⑥. Two-hand arm errors so far: test split ④ 7.01 / ⑥ 5.61 / ⑬ 4.00; test + eval pooled
④ 7.01 / ⑥ 5.76 / ⑬ 4.19.

# Aggregation without the gripper-specific rule (EXPLORATORY, written 2026-12-23 15:10 JST before running; evaluation only)
Owner's question: solve the problem without `--gripper-agg-weight` / `--gripper-agg-fade` on the robot. What that rule does (src/rt_control_ACT_xela.py
`_reopening_grippers`): only while a gripper is observed closed (width < 0.025), the plans queried at least 3 steps after it closed are averaged with
newest-first weights exp(-w·age); if that width is > 0.035, the older plans of this gripper are dropped (its width continues from the last 3 queries) and
the older plans of its arm fade out linearly over `fade` steps. Otherwise nothing changes. So the fade is started by the gripper's own reopen decision.
Here every rule is applied in the same way to all 18 outputs (arm and gripper), nothing depends on the gripper:
  a `plain`   ACT temporal ensemble, k = 0.01 (oldest covering plan weight 1, then exp(-k) …), as on the robot without the option
  b `raw`     first action of the newest plan at every step
  c `new2`, `new5`  all covering plans, weight exp(-age/τ), τ = 2, 5 steps (newest plans dominate)
  d `last3`, `last5` uniform mean of the newest 3 / 5 covering plans
  e `ref`     the current robot setting (k = 0.01 + gripper weight 1, fade 10)
Models ④, ⑬, OFF16K; BinaryGrippers after every rule, as on the robot. Script `agg_compare.py`, one process, memory cap, -> out/agg_<name>.csv, out/agg_compare.txt.
Measured: (1) torque-corrected closed-loop rollout of eval_goal_act.py (same 115 scenes; image frozen at the close, perfect tracking), plain config only:
opening on 45 synthetic misses, wrong opening on 45 firm grasps, opening on 25 real misses, max arm step after the close. (2) held-out demos (test + eval,
40), open loop: a plan at every frame from the recorded observation, each rule run over the sequence: wrong openings while the demo holds (binary command
opens while the demo hand holds; events and fraction of held steps), two-hand arm error (command at t vs recorded state t+1, deg, frames where both
hands hold), smoothness of the arm command (per-step change, max over joints: 95 % and max, deg; jerk = 3rd difference ×10³, 95 %, deg/s³) against the
same numbers of the recorded demos. No pass/fail; open loop does not show the drift a real closed loop would have.
## Result (15:35 JST, out/agg_compare.txt; one seed per model) and one added test
- `plain` never reopens: synthetic misses 0–1/45, real misses 0/25 (④, ⑬, OFF16K). `ref` 38–45/45 and 24–25/25, firm wrong opens 1/45.
- In the rollout that starts at the recorded close, every newest-favouring rule (raw/new/last) opens at step 0 in every mode, firm grasps included
  (25–40/45). Reason, checked on the recorded plans (④): at the frame the robot closed, the newest plan's first width is still > 35 mm in 80 % of the
  scenes (held-out demos at their own close: 15 %): on the robot the close came from older plans. The start is therefore unfair to these rules.
- Added (not in the plan above): `selfclose` = each rule closes by itself (closed loop from 20 steps before the recorded close, recorded images until
  its own close, then frozen; touch from its own close on). out/run_agg_selfclose.log. Opens on synthetic / real misses (scenes where it closed),
  firm wrong opens, median close delay vs the recording:
    ④      raw closes 2/45; new5 21/42, 7/23, 0, +1.2 s; last5 16/32, 9/19, 0, +2.0 s; ref 45/45, 25/25, 1
    ⑬      raw 21/41, 12/22, 0, +0.7 s; last3 13/44, 9/23, 0; new5 2/44, 4/25; ref 33/45, 23/25, 5
    OFF16K last5 38/42, 13/21, 1, +0.7 s; new2 32/40, 11/20, 0, +0.8 s; raw closes 26/45; ref 45/45, 24/25, 1
- Held-out demos (open loop): wrong openings while held, events: uniform rules 2–15, ref 4–15, plain 0. Two-hand arm error: newest rules lower
  (④ 5.9 vs 6.4°, ⑬ 2.1 vs 4.1°). Arm step 95 %: plain 1.0°, ref 1.1°, new5 1.6–1.7°, raw 2.3–2.6°; demos themselves 2.7°. Jerk 95 %: plain ~100,
  ref ~130, new5 400–470, raw ~3000; demos 3200 deg/s³ (recorded joints are noisy at 10 Hz).

# B: plan-disagreement reset for all outputs (EXPLORATORY, written about 15:38 JST on 2026-12-23, before running; evaluation only)
Rule `reset` (one rule for all 18 outputs, no gripper state, no timing constant tied to the gripper): the plain ACT ensemble (k = 0.01). At every
step d = (mean of the 3 newest covering plans, newest-first weights exp(-age)) − (ensemble value), per channel. D = max over the 18 channels of |d_c| / s_c,
s_c = std of d_c over all steps of the 100 TRAINING demos (open loop, plan at every frame). Threshold τ = 95 % quantile over the training demos of each
demo's max D (95 % of the training demos never trigger; same convention as ⑤'s rewind threshold). When D > τ, every plan queried more than 2 steps
earlier starts fading: its weight is multiplied by max(0, 1 − (steps since its fade started)/10), for all channels. τ, s_c per model; nothing from
the test/eval demos or robot runs.
Main test = `selfclose` rollout (README above), with `ref` (current robot rule) under the same rollout as reference. Per model (④, ⑬, OFF16K) B passes if all:
  1 closes: ≥ 44/45 in ctrl and in miss, ≥ 24/25 in real;     2 median closing delay ≤ ref's + 0.3 s
  3 opens on synthetic misses ≥ 38/45 and on real misses ≥ 20/25 (scenes where it closed)
  4 wrong opens on firm grasps ≤ 2/45                          5 wrong openings while held on the 40 unseen demos (open loop) ≤ ref's count
  6 max arm step change in the selfclose rollout ≤ ref's + 2°
Also reported: trigger rate on unseen demos, the other numbers of agg_compare.
Cause checks (no criteria): (i) at robot closes (115 scenes, frame c) and at the closes of the 40 unseen demos, change only one input and read the
plan's width over steps 0–4: the observed width of that hand (open 50 mm / half 25 mm / closed 0), the image (frame c−10 / c+5), the touch of that
hand (open baseline / recorded c+10), the arm joints of that arm (pose at c−10). (ii) Is the robot where demos close? Arm pose at the close vs the
demo close poses (nearest-neighbour distance, robot vs demo leave-one-out) and the image offset opening−gripper (geom features) at the close.
(iii) Feasibility of an intent label from the 100 training demos' widths: onset of each closing / opening motion, how many are found unambiguously,
lead of the onset over the observed width crossing 25 mm and 10 mm.
## B result (16:00 JST, out/agg_compare.txt "== B", out/run_cause.log; one seed per model). Criteria unchanged.
reset vs ref under selfclose (closed ctrl/miss/real; opens synthetic / real; firm wrong opens; median close vs recording; max arm step; unseen-demo wrong opens):
  ④      44/44/24; 36/44, 20/24; 3; −0.1 s (ref −0.1); 10.0° (ref 8.4); 6 (ref 13)     -> fails 3 (synthetic) and 4
  ⑬      45/45/25; 21/45, 17/25; 9; −0.1 s (ref −0.3); 10.8° (ref 10.8); 3 (ref 4)   -> fails 3, 4
  OFF16K 43/43/24; 36/43, 19/24; 1; −0.2 s (ref −0.2); 11.0° (ref 6.0); 4 (ref 15)    -> fails 1, 3, 6
τ = 13.3 (all three). Although 95 % of the training demos never exceed τ without resets, the rule triggers on all 40 unseen demos (≈33 steps each).
Cause checks: (i) the newest plan's width does not copy the observed width (setting it open even LOWERS the planned width); the touch of that hand
decides it: at robot firm closes, recorded touch of c+10 -> plan closed (−0.5 mm, ④), open-hand touch -> 44 mm; image c+5 moves it a little in ⑬
(36 -> 22 mm), arm joints not at all. At the close frame the robot's touch has not yet risen (half of its change at c+2; demos c+1), so the newest
plan still says open; the decision to close lives in the older plans. (ii) the robot closes where demos close: nearest training close pose 2.3–2.9°
(unseen demos 3.0–3.2°), image offsets alike (except right misses, 14 px lower), closing stroke 3 steps in both. (iii) intent label from widths:
onsets found for 204/206 closings and 207/207 openings, but they lead the 25 mm crossing by only 3 steps (p10 2, p90 3): the demo gripper itself
moves in ~0.3 s, so such a label adds ≤ 0.3 s of lead.

# Pre-check: intent target and aggregation-aware loss in the small predictor (EXPLORATORY, written 2026-12-23 ~16:05 JST before running)
Predictor = step 3's A1 (concatenation MLP on frozen ④ image features + states, value and 3-step change; touch through the empty-pattern removal;
output the 50-step width chunk of both grippers, L1), trained on the 100 training demos, 3 seeds, 40 epochs. Variants:
  v0 target = observed widths t+1..t+50 (as A1)
  v1 target = open/close intent: per hand 0.05 m until the onset of a closing motion, 0 m from it until the onset of the next opening motion
     (onset = last step before the 25 mm crossing where the width moved < 0.5 mm/step; cause_check (iii)), same normalisation as v0
  v2 v0 + aggregation-aware loss: for an anchor t the uniform mean of the plans made at t, t-1, …, t-7 for the times t+1..t+43 (aligned), L1 against
     the anchor's target, weight 1 (anchors < 7 steps into an episode skipped). A uniform window of 8 plans stands in for the k = 0.01 ensemble.
  v3 v1 + v2
Rules (all applied to the 2 width channels only, since the predictor has no arm output): raw (newest plan) and plain (ACT weights, k = 0.01), plus
ref (the current gripper rule, reference only). Binary gripper as on the robot.
Tests: (a) the 40 unseen demos, open loop (recorded inputs): binary close time against the onset of the recorded closing motion (timely = within ±3
steps), wrong openings while the recorded width stays < 25 mm for the next 5 steps. (b) robot approach, closed loop on the width and the touch of the
hand only: from 60 steps before the recorded close c, recorded images / joints / torque until the predictor's own binary close, then image and joints
frozen (the predictor cannot move the arm; ACT's selfclose moved it); touch of the hand = open baseline until its own close, then R.tactile (ctrl:
recorded firm touch, miss: empty pattern, real: recorded) by steps since its own close. Own close timely = within c ± 5. Opening counted in the
100 steps after the own close; also by steps since closing (0–3, 4–10, 11–20, 21–40, >40).
Reference (ACT, current rule, ACT selfclose): ④ closes 45/45 at median c−1, opens 45/45 synthetic, 25/25 real, firm 1/45.
A variant passes with a rule (raw or plain, never ref) if, in at least 2 of 3 seeds: 1 timely closes ≥ 90 % on unseen demos and on robot approach
(each mode); 2 opens on synthetic misses ≥ 38/45 and on real misses ≥ 20/25; 3 firm wrong opens ≤ 2/45 and unseen-demo wrong openings ≤ those of
the same seed's v0 + ref. An ACT training is recommended only for a variant that passes; v0 is expected to fail with raw/plain (as ④ did).
Known risk for v1: "closing without touch -> keep closing" may remove the reopening; shown by the opening-vs-steps-since-closing table.
## Pre-check result (16:20 JST, out_xform/intent.txt; criteria unchanged). No variant passes.
- plain (k = 0.01) never opens for any variant (0 everywhere). So the aggregation-aware loss (window of 8) does not make a reopening survive plain averaging.
- v0 raw: robot closes late (median +6..+8 steps; timely 7–44 %), opens synthetic 6–15/45, real 14/25.
- v1 raw (intent target): robot closes on time (98–100 %, median −2), opens synthetic 41–45/45, real 24–25/25, mostly 11–20 steps after the close
  (the feared "keep closing" did not happen), BUT firm wrong opens 9–23/45 and unseen-demo wrong openings 25–28 (v0 + ref 5–6); unseen-demo
  timely closings 65–71 %. -> fails 1 (demos) and 3.
- v2 ≈ v0; v3 ≈ v1 with somewhat fewer demo wrong openings (16–26), firm 9–24/45.
Reading: the intent target fixes the closing time without the gripper rule and keeps the reopening, but this predictor cannot tell a firm grasp from
a miss well enough without the gripper rule's averaging; its discrimination is far below ACT's (④ + ref: firm 1/45).

# Pre-check round 2 (last small-predictor round; EXPLORATORY, written ~16:30 JST before running), precheck_intent2.py -> out_xform/intent2.txt
v1 (intent target), newest-plan-only (raw), one factor at a time: v1a + ④'s augmentation (joints and torque inputs zeroed with p 0.3, touch baseline
offset p 0.8 × 1.5 baseline spread, as step 3's A2); v1b larger predictor (3 hidden layers of 1024 instead of 2 of 512); v1c both. v0 and v1 rerun
as references (v0 + ref gives the demo wrong-opening reference). 3 seeds, same tests and the same pass criteria as round 1.
Nothing is tuned: the augmentation copies ④'s values and the larger size is fixed in advance. The evaluation scenes (robot scenes, unseen demos) have
been reused many times today, so no choice is made on them; if anything had to be tuned it would be on held-out folds of the 100 training demos.
Also reported: for wrong openings on firm grasps and during demo holding: seed, hand, steps since the close, touch at that moment relative to the
firm level, and whether the gripper re-closes within 3 steps (single pulse).
## Round 2 result (16:45 JST, out_xform/intent2.txt). No variant passes; criteria unchanged.
raw rule, per seed: v1 firm wrong opens 9–23/45, synthetic opens 41–45, real 24–25, demo wrong openings 25–28. v1a (④ augmentation): firm 3–7, but
synthetic 11–14, real 17–18, demo 26–31. v1b (larger): worse (firm 5–29, demo 34–55). v1c: firm 2–10, synthetic 13–20, real 15–19, demo 34–44.
The augmentation trades opening for fewer wrong opens; no variant separates firm grasps from misses.
Wrong openings: firm grasps (robot approach) open at a median of 17 steps after the own close (v1, v1b), touch at its firm level (0.95–1.04 of c+10),
not single pulses (re-closed within 3 steps: 0 %). Note: R.tactile holds the touch constant from 15 steps after the close and the arm/image are frozen,
so from then on the inputs stop changing, which never happens in the demos; this test may be pessimistic for firm grasps. In unseen demos the wrong
openings are late (left hand ~170 steps after the close, touch 0.5–0.75 of the hold median; right hand ~50 steps, touch ~0.9), rarely pulses (0–33 %).

# ⑭: ⑬ + gripper intent targets (src/intent_target_act.py), written ~17:15 JST 2026-12-23 before any training. Last step of this direction.
Design: ⑬ exactly (hand split, ④'s settings, 100 training demos, seed 0, 16000 epochs, validation every epoch as in ⑬, checkpoints 16000/last/best),
one change: the gripper targets (channels 7, 8, 16, 17) are the open/close intent from motion onsets (rule above, no fitted parameter; applied
to each episode's own widths). Inputs keep the observed widths; normalization = ⑬'s (unchanged action statistics). Checks before training:
test_intent_target.py (identical samples except gripper targets; 206 closings / 207 openings; intent leads the 25 mm crossing by 1–3 steps;
out/intent_target_examples.png) and a dry run of training + evaluation.
Evaluation (agg_compare.py M14; eval_act.py demos / reach): one rule for all outputs, no gripper-specific setting: `raw` (newest plan only) = main,
`plain` (k = 0.01) = secondary; reference ⑬ with `ref` (current robot rule). Self-closing rollout in two touch modes: hold (as before: touch held
from 15 steps after the own close, image frozen) and vary (touch keeps changing as recorded; synthetic misses = empty pattern + the scene's own
recorded holding noise); openings counted before / from 15 steps after the own close.
⑭ passes (raw rule) if ALL hold in BOTH touch modes:
  1 closes ≥ 44/45 (ctrl, miss) and ≥ 24/25 (real); |median own close − recorded close| ≤ 5 steps
  2 opens on synthetic misses ≥ 38/45 and real misses ≥ 20/25
  3 wrong opens on firm grasps ≤ 2/45; wrong openings while held on the 40 unseen demos ≤ ⑬ + ref's count
  4 two-hand arm error on the test split (eval_act demos) ≤ 4.30°; 5 right-arm following 0.9–1.1; 6 max arm step ≤ ⑬ + ref's + 2°
If ⑭ fails, this direction (solving reopening without the gripper rule by targets / aggregation) ends; no further variants.

# Added measures: reopening delay and arm motion before reopening (written ~16:45 JST 2026-12-23 AFTER seeing the real-robot result of ④/⑬
(analysis/real_m4_m13_1223: ⑬ reopened 11/11 first misses but 25–123 steps after the close and moved the arm on meanwhile; ④ 2/2 after 10–13
steps, arm nearly still), BEFORE seeing any ⑫b / ⑭ result. Existing criteria unchanged; these are reported, not pass/fail.)
For every model, rollouts as before (rule `ref` as on the robot runs r2; rollout from the recorded close and selfclose): steps from the close to
the first opening (median, 90 %, share within 5 / 10 / 20 steps), arm motion between the close and the opening on misses (rms joint change of that
arm, deg, and hand displacement in the image by the linear joint->pixel fit of evaluate.pixel, px), and the same motion on firm grasps after the
same numbers of steps (10, 30, 60). Re-scored now for ④ and ⑬ (⑥'s checkpoint no longer exists on this PC). Then an open-loop check on today's
real first misses and firm first grasps (recorded inputs, both models) and a touch swap (miss <-> firm touch at the same steps since the close)
to see whether ⑬'s arm plans the pull-up on a miss while ④'s does not. Script reopen_timing.py -> out/reopen_timing.txt.
## Added measures: result (17:00 JST, out/reopen_timing.txt, out/reopen_openloop.csv)
- Rollout from the recorded close, rule ref: ④ opens median 4 (synthetic) / 6 (real) steps after the close, within 10 steps 38/45 and 20/25; ⑬
  median 22 / 22, within 10 steps 1/45 and 5/25. Arm travel before the opening on real misses: ④ 2.0° (4 px), ⑬ 5.3° (18 px). So the offline
  rollout reproduces the direction of the robot difference (robot: ④ 10–13 steps, 1–2°; ⑬ 25–123 steps, 5–15°), with shorter delays (image frozen).
  The selfclose rollout hides it (both median 4).
- Open loop on today's real first closes (21 misses, 58 firm grasps, recorded inputs): ④'s plan says open on misses (first width > 35 mm in 62–94 %
  of frames from k = 6) and on no firm grasp; its arm plan on misses moves the hand down/still (dy20 +0.6..+6 px), on grasps it pulls up (−4..−5 px).
  Swapping the touch flips both: miss + firm touch -> no opening, pull-up; grasp + miss touch -> opens (24–84 %), no pull-up.
  ⑬'s plan on the same misses opens in only 0–11 % of frames from k = 3, its arm plans the pull-up (−10..−12 px over 20 steps, larger than on
  grasps), and the touch swap changes neither (arm by construction; gripper 0–3 %). So in ⑬ the arm cannot stop on an empty close and the gripper
  barely uses the touch either: the reopening waits until the image/joints look wrong. ⑬'s lower arm error is bought with this.
- Consequence for ⑭ (built on ⑬): it inherits the arm that cannot see the touch.

# ⑭ base changed to ④ (17:15 JST 2026-12-23, before any ⑭ training; supersedes the base-dependent parts of the "⑭" section)
Reason: ⑬'s arm keeps pulling up on a miss (section above) and ⑭ would inherit it. ⑭ is now ④ exactly (plain ACT, no hand split, ④'s settings,
100 training demos, seed 0, 16000 epochs, validation every epoch) + the gripper intent targets as the single change; the comparison is ④ vs ⑭.
Checkpoints log/sock_v4/off_nogeom_noattn_intent (no modality_split.json; the launcher refuses one). Rules: raw (main) and plain, no gripper-specific
setting; reference ④ + ref. Criteria: 1, 2, 3 of the ⑭ section unchanged (⑬ + ref -> ④ + ref as the reference of 3 and 6). Replaced:
  4 two-hand arm error (test split) ≤ 7.50° (④ 7.01° + 0.5° allowance; ④'s seed spread is unknown, the allowance is set here, not measured)
  5 right-arm following ≥ 0.65 (④ 0.71 − 0.06, same reasoning)
  7 (new metrics, recorded misses) open loop on today's 21 real first misses: median planned hand motion over 20 steps (dy20) for k = 6..30 not
    more upward than ④'s by over 2 px, and the plan says open (first width > 35 mm) in ≥ 50 % of those frames
  8 rollout from the recorded close (raw rule): openings within 10 steps of the close ≥ ④ + ref's count − 3 (synthetic: 38, real: 20)

## Arm-motion metrics beside the arm error (written 2026-12-23 17:15 JST, BEFORE any ⑫b / ⑭ result and before computing them for OFF16K / ④ / ⑬)
Reason: analysis/arm_hold_on_miss found that a plan that never moves the arm scores 3.85 deg on the two-hand demo arm error, below ⑬ (4.18) and ④ (7.00),
so the arm error alone rewards small motion. These numbers are reported BESIDE the existing criteria (⑫b, ⑭: arm error ≤ 7.50 deg etc.); nothing is replaced.
Script: arm_motion.py (same 40 unseen demos, same frames as progress_act/evaluate.demos: every 5th step, horizon m = min(30, rest), 14 arm joints).
Per frame t, arm a (7 joints), step k < m: planned P_k = chunk[k] - S[t], recorded R_k = S[t+1+k] - S[t] (rad -> deg).
- hold-still baseline: the arm error of P_k = 0 (chunk = S[t]).
- motion ratio = Σ_k|P_k| / Σ_k|R_k| (vector norms), pooled over the frames of a stage, and median of per-frame ratios over frames whose recorded
  motion at the horizon is ≥ 1 deg rms ("moving frames").
- direction agreement = cos between P and R flattened over k and joints, median over moving frames.
- error split: e_k = P_k - R_k. If |R_k| ≥ 0.5 deg rms, along_k = <e_k, R_k/|R_k|> (signed; < 0 = behind the recorded path) and off_k = the rest of e_k;
  if |R_k| < 0.5 deg the whole e_k counts as off. Reported as rms per joint (norm / sqrt 7): mean |along|, mean signed along, mean off.
- stages by the hold detector of the earlier evaluations (progress_encoder/segment.holds): pre = no hand has held yet, one, two, after = no hand
  holds after a hold.
- wrong arm stop while holding (demos): a frame of a holding hand's arm whose planned 20-step change is < 1 deg rms while the recorded one is ≥ 2 deg.
  Also reported: how often the demos themselves stop (recorded < 1 deg) on holding frames.
- wrong arm stop on today's 58 firm real grasps (closes.csv label grasp, n == 1; frames k = 6..60 as reopen_timing openloop): planned 20-step change of
  that hand's arm < 1 deg rms (no ground truth there: the recorded motion is the executed model's). Compared with the demo stop rate above.
Thresholds 0.5 / 1 / 2 deg set by hand, no pass/fail attached. Models: OFF16K, ④, ⑬ now; ⑫b and ⑭ when trained.
### Result for OFF16K / ④ / ⑬ (17:20 JST; out/arm_motion.txt, out/arm_motion_<model>_{demos,real}.csv)
Hold-still baseline reproduced: two-hand 3.86 deg (arm_hold_on_miss: 3.85). No model beats it on the two-hand arm error (⑬ 4.19, ④ 7.01, OFF16K 7.08).
| stage two (one) | arm err | ratio planned/recorded | cos (moving) | along (signed) | off-path |
|---|---|---|---|---|---|
| OFF16K | 7.08 (5.26) | 1.78 (2.24) | .37 (.28) | -2.30 (-1.39) | 6.66 (5.26) |
| ④ | 7.01 (5.23) | 1.77 (2.22) | .37 (.26) | -2.17 (-1.50) | 6.59 (5.23) |
| ⑬ | 4.19 (3.26) | 1.13 (1.39) | .61 (.44) | -2.13 (-1.46) | 3.50 (3.00) |
All three are equally behind the recorded progress (along ≈ -2.1 deg two-hand); ④ / OFF16K's extra error is off-path (plans 1.8x as long, direction
cos .37). ⑬ moves about the recorded amount (1.1x) in a closer direction (.61), so its lower error is not only smaller motion. Pre-grasp: all ≈ 2.9-3.1
(hold still 2.30). Wrong stops while holding (demos, recorded ≥ 2 deg): OFF16K 0, ④ 0, ⑬ 6 / 1944; demos themselves stop on 7.6 % of holding frames.
Firm real grasps, planned < 1 deg: OFF16K 0 %, ④ 0.7 %, ⑬ 4.4 % of 406 frames (58 closes).

## ⑭ secondary evaluations: fixed arm/gripper split and a stall check with tracking lag (written 2026-12-23 18:50 JST, BEFORE any ⑭ result; main criteria unchanged)
Reason: analysis/arm_hold_on_miss (last section) finds that executing only the newest plan's first action likely stalls the real arm (first target only
~0.2 deg ahead, the robot follows 11-40 % of the gap per step). Our rollouts / selfclose set the joints to the command (perfect tracking) and cannot show it.
1. Setting "mix" (agg_compare.py rule `mix`, class Mix): arm and all non-gripper channels = the controller's plain ensemble (k = 0.01, no gripper rule);
   gripper channels 7/8/16/17 = the newest plan's first action. No fade, no switching on the gripper state. This still treats arm and gripper
   differently; it is a fixed setting, not a state-triggered rule like the current r2 rule (--gripper-agg-weight 1 --gripper-agg-fade 10).
   Run for ⑭ with the same measures as the main criteria (M14 selfclose touch hold / vary: closes, opens, wrong opens of firm grasps; T: rollout from the
   recorded close, openings within 10 steps) and for ④ and ⑬ as references. Reported beside the main criteria, no pass/fail.
2. Stall check: stall_m14.py = a copy of arm_hold_on_miss/stall.py (their files are read, not changed; same 10 unseen test demos with SKIP 2, same fitted
   response out/dyn.npz, lag 1, nearest-demo-frame images). Rules: ens (= the arm of "mix" and of the current controller) and raw (= newest plan only for
   all outputs). ⑭ is run here; ④ and ⑬ are taken from arm_hold_on_miss/out/stall_m4_1.csv and stall_m13_1.csv (same code and demos; the copy reproduces
   their ④ raw numbers on the first demo exactly). Because the images are stand-ins, only the RANKING of models / rules (approach and pull reached,
   reached fraction) is reported, no absolute claim.
3. ⑭'s verdict will state: passing the main criteria with newest-plan-only for all outputs (rule raw) is not evidence that the arm moves on the real
   robot; the stall check and the "mix" setting are what speak to that, and both are approximate.
### References ④ / ⑬ under "mix" (19:05 JST; out/run_mix_refs.log, out/agg_{m4,m13}_mix_*.csv)
selfclose (M14, touch hold / vary; 45 synthetic closes ctrl = firm, miss; 25 real):
| model + mix | closes (ctrl/miss, real) | close delay med | opens on miss (synthetic, real) | wrong opens firm (ctrl) | demo wrong opens while held |
|---|---|---|---|---|---|
| ④ | 3/45, 1/25 | +35 steps | 0, 1 | 0 | 11 |
| ⑬ | 39/45, 21/25 | +6 steps | 24-27/39, 17-18/21 | 0-1 | 4 |
Rollout from the recorded close (T): every model opens at step 0 even on firm grasps (④ 32/45, ⑬ 31/45 ctrl) — the known artefact that robot
closes come from old plans; not informative for mix. ④'s newest plan does not close by itself, so ④ + mix cannot close.

## Augmentation paths of ⑭ / ⑬ / ⑫b (checked 2026-12-23 19:25 JST, BEFORE ⑫b's and ⑭'s results; code read-only + CPU tests)
- Data-side augmentations (src/utils.py:155-171 empty pattern, tactile offset, scene shift relabel of the arm joints; :209-213 rgb / shadow / geometry;
  mask, occlusion) change qpos / images / targets before the model, so every model path gets them. ⑭: test_intent_fullaug.py with all of ④'s
  augmentations on and the same numpy / torch seeds -> every returned item identical to the unpatched dataset except the gripper targets (12 samples,
  out/intent_fullaug_check.txt); intent_target_act.py:68-75 only overwrites channels 7/8/16/17, :94 builds the plain ACT (imitate_episodes.make_policy).
- Joint/torque token dropout (proprio_dropout 0.3, detr_vae.py:186-190, drop_token :311): test_dropout_paths.py (train mode, fixed seed, perturb only
  the 36 joint+torque channels; share of samples whose output does not change = dropped), out/dropout_paths.txt:
  ④ arm .32 / gripper .32; ⑭ (dry-run ckpt) .32 / .32; ⑬ .29 / .29 (touch never reaches ⑬'s arm: 1.00 unchanged by a touch change);
  ⑫b arm .00 / gripper .28.
- ⑫b DIFFERS from ④: its arm branches read the raw joints and torque (modality_weight_act.py:78-79, mw_proj on proprio[:, :18] / [18:36]) with no
  drop_token; only ④'s path inside ⑫b (gripper and all non-arm outputs, :73-74) gets the dropout. tactile_dropout is 0 in all models, so touch is never
  dropped anywhere. The CVAE encoder sees undropped joints in all models (as in ④).
  Plausible effects (not tested; would need a retrain): the joints / torque branches can always use the exact current pose, so their variance can shrink
  on training data -> overconfidence (the rising validation mw_nll fits this) and more weight on them. Training-log weights at ~epoch 10000 are image .42,
  joints .24, torque .16, left / right touch .08-.10 each, so the image is NOT down-weighted; touch is low, but whether that comes from this difference is
  unknown. The comparison of ⑫b with ④ / ⑬ must state this difference; ⑫b is not stopped (nearly finished).
- ⑭ is not affected: queue left as is.

## Demo step ≠ robot step (checked 2026-12-23 19:45 JST, read-only, BEFORE ⑫b's and ⑭'s results; demo_timing.py -> out/demo_timing.txt)
20 of the 100 training demos (every 5th), inside the trimmed training interval: saved camera steps 0.134 s apart (mean; median 0.141, sd 0.021,
p5 0.071 / p95 0.143; the camera delivers ~14 Hz and the recorder takes the latest frame). The joint samples saved with each step (matched to the raw
robot messages, 100 % matched) are 0.134 s apart too (median 0.134, sd 0.016, p5 0.127 / p95 0.142). So the demos (images AND the training states /
targets) run at ~7.45 Hz although experiment.yaml says rate_hz 10. The robot runs at 0.1016 s per step (40 runs of 12-23). The policy is trained and run
per step, so on the robot every plan is played ~1.32x faster in wall time than the demo motion it imitates.
Reporting from here on: times in STEPS first; seconds only separately, as demo time (x 0.134 s) and robot time (x 0.102 s). Earlier README seconds
were steps x 0.1 s. Where it matters:
- closing delay and steps to reopening (selfclose / rollout / real): compare in steps; e.g. ⑬ raw close delay 7 steps = 0.94 s demo / 0.71 s robot,
  ④ reopening 4-6 steps = 0.54-0.80 s demo / 0.41-0.61 s robot;
- touch onset after closing: demo 1 step (0.13 s), robot 2 steps (0.20 s) — later on the robot in steps AND in seconds;
- gripper closing takes 3 steps in both: 0.40 s in the demos, 0.30 s on the robot (faster commanded closing on the robot), so touch arrives later
  relative to the finished close on the robot;
- the stall simulation (arm_hold_on_miss/stall.py, stall_m14.py): the response model is fitted per robot step (0.102 s) and the policy is queried per
  step, as on the robot, so lag per step matches the robot; but the targets and the progress check are demo frames (0.134 s each). Its time_ratio is
  therefore robot steps / demo steps, not seconds (x 0.76 in wall time). Ranking only, as stated.
Training, data and the queued ⑭ are not changed.

## ⑫b result (21:15 JST; analysis/progress_act/out/m12b_arm_weight.txt, out/run_m12b_extra.log; one seed). Steps = model steps (demo 0.134 s, robot 0.102 s)
Differences to keep in mind (recorded before the results): ⑫b's arm branches get NO joint/torque dropout (④, ⑬, ⑭ do); demo step 0.134 s.
| criterion | ⑫b | reference | verdict |
|---|---|---|---|
| 1 synthetic misses open ≥ 38/45, firm wrong opens ≤ 2/45 (rollout, plain config) | 44/45, 1/45 | ⑬ 38/45 | PASS |
| 2 two-hand arm error, test split ≤ 4.30° | 5.22° (eval 5.95) | ⑬ 4.00, ④ 7.01 | FAIL |
| 3 right-arm following on real starts 0.9-1.1 | 0.73 [0.65, 0.81] (demo_test 0.82) | ⑬ 1.07, ④ 0.71, ⑥ 0.99 (128 starts; ⑫b 161) | FAIL |
| 4 stage-wise weight shift beyond the null + swap test | L eta² .30 (null .06), R .24 (.05); swap Spearman 1.00 | — | PASS |
⑫b FAILS (2 and 3). Stage weights (own hand open -> firm): image .59 -> .35, joints .18 -> .25, own touch .04 -> .15 (L arm).
Added measures:
- arm motion, two-hand: error 5.40 (hold still 3.86), path ratio 1.40, cos .48, off-path 4.83 — between ④ (7.01, 1.77, .37, 6.59) and ⑬ (4.19, 1.13,
  .61, 3.50). Wrong stops while holding: demos 0, firm real grasps 2.5 % (④ 0.7, ⑬ 4.4).
- open loop on today's real first closes (k 6-30): learned weight of the own hand's touch in its arm: misses .016, firm grasps .093. Swapping the touch
  moves it (miss + firm touch .092, grasp + miss touch .015): the arm trusts touch only when it reports contact, so on a miss the arm runs on image
  (.43) + joints (.34). Arm plan on misses dy20 -3.4 px (④ +3.0, ⑬ about -10..-12: pulls up, less than ⑬), with the firm touch -4.8.
  Gripper (④'s path) on misses opens in 38 % of plans (④ 83 %), with the firm touch 1 %; grasp + miss touch 14 % (④ 64 %).
- reopening, rule ref: rollout from the recorded close median 15.5 (synthetic) / 4 (real) steps, within 10 steps 16/45, 17/25 (④ 38, 20; ⑬ 1, 5);
  selfclose within 10 steps 34/45, 17/25 (④ 42, 20; ⑬ 24, 16). With only the newest plan (raw), selfclose closes 33/45 at +7 steps and rarely reopens soon.
### Right-arm following on the same scenes (21:30 JST; reach_common.py -> out/reach_common.txt; ④ / ⑬ re-run on the current 161 real scenes)
Real, 161 common scenes: ④ 0.78 [0.66, 0.89], ⑬ 1.08 [0.97, 1.19], ⑫b 0.73 [0.65, 0.81]; paired differences ⑬ - ④ +0.31 [+0.20, +0.41],
⑬ - ⑫b +0.35 [+0.27, +0.43], ④ - ⑫b +0.05 [-0.04, +0.14]. demo_test (23): ④ 1.20, ⑬ 1.32, ⑫b 0.82 (⑫b below both, intervals of the differences exclude 0).
Ordering unchanged (⑬ > ④ ≈ ⑫b on real); ⑫b's criterion 3 stays FAIL. ④ moved from 0.71 (128 scenes) to 0.78 (161). ⑭ will be scored on the same set.

# ⑭ result (2026-12-24 01:20 JST; analysis/progress_act/out/m14_intent.txt, out/run_m14_secondary.log; one seed). Steps = model steps (demo 0.134 s, robot 0.102 s)
Main rule raw (newest plan only, all outputs); both touch modes gave the same counts unless noted.
| criterion | ⑭ (raw) | reference | verdict |
|---|---|---|---|
| 1 closes ≥ 44/45, ≥ 24/25; median close within 5 steps | 31/45, 18/25; +13.5 steps (synthetic +7, real +18) | ④ + ref 45, 25, -1 | FAIL |
| 2 opens on misses ≥ 38/45, ≥ 20/25 | 22/45, 10/25 | ④ + ref 45, 25 | FAIL |
| 3 firm wrong opens ≤ 2/45; demo wrong openings ≤ ④ + ref's | 1/45; 16 (④ + ref 13) | | FAIL |
| 4 two-hand arm error ≤ 7.50° | 6.95° | ④ 7.01 | PASS |
| 5 right-arm following ≥ 0.65 | 0.86 [0.74, 0.98] (161 common scenes) | ④ 0.78, ⑬ 1.08, ⑫b 0.73; ⑭ - ④ +0.08 [+0.03, +0.15] | PASS |
| 6 max arm step ≤ ④ + ref's + 2° (10.41) | 16.35 | ④ + ref 8.41 | FAIL |
| 7 real misses open loop (k 6-30): dy20 not > 2 px more upward than ④; plan open ≥ 50 % | +3.88 px (④ +2.96); 68 % (④ 83 %) | | PASS |
| 8 rollout from the recorded close, opens within 10 steps ≥ 35 / 17 | 42/45, 23/25 | — | PASS, but raw also opens 25/45 firm grasps at step 0 (artefact) |
⑭ FAILS (1, 2, 3, 6). Per the pre-registered rule this direction (reopening without the gripper rule by targets / aggregation) ends here.
Passing items with newest-plan-only are NOT evidence that the arm moves on the real robot (see the stall check below).
Gripper uses touch: on real misses the plan opens in 68 % of frames, with a firm grasp's touch 2 %; a grasp with a miss's touch opens 42 % (④ 64 %).
For reference (not a criterion): ⑭ + the current robot rule ref closes 45/45, 25/25, opens 45/45 synthetic, 22/25 real (selfclose), ≈ ④ + ref.
Secondary (no pass/fail):
- mix (arm plain ensemble, gripper newest plan; still treats arm and gripper differently, fixed setting): closes 31/45, 17/25 at +8 steps, opens
  25/31 synthetic, 10-11/17 real, firm wrong 1, demo wrong openings 16. ④ + mix closes 3/45; ⑬ + mix 39/45 at +6, opens 24-27/39, 17-18/21.
- arm motion: identical to ④ (two-hand error 6.99, ratio 1.76, cos .37, off-path 6.59); no wrong stops (demos 0, firm real grasps 0 %).
- stall check with lag (15 unseen test demos, SKIP 2). DEVIATION: arm_hold_on_miss's ④ / ⑬ files cover only 10 demos with 5 in common, so ④ and ⑬
  were re-run with stall_m14.py on the same 15 demos. Reached (approach / pull), ens: ⑬ 7 / 9, ⑭ 5 / 4, ④ 4 / 6; raw: ④ 0 / 0, ⑬ 0 / 1, ⑭ 1 / 1
  (all stall). Ranking only: newest-plan-only stalls for every model, ⑭ included; with the averaged arm ⑭ is not better than ④.
