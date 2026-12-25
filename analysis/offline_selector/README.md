# Offline action selector for frozen ④ (Temporal Action Selection idea, arXiv 2511.04421, trained offline)
Design written 2026-12-24 ~02:35 JST, BEFORE any training or any selector number was seen. Known beforehand: the audit's results (rl_data_audit), the failed demo-supervised selector (tas_feasibility).
No robot, ④ frozen, nothing outside this folder changed. base.py = guards (stops if rt_control starts or < 5 GB free), extract.py = ④'s plans and encoder features on every step.

## What is learnt
At every step choose ONE of 6 candidates for ALL 18 outputs together (arm and gripper the same candidate): avg = the present average (exp(-.01 i), 50 plans, no gripper rule), a0 = newest plan,
b1 = mean of the plans of age 1-4, b2 = 5-14, b3 = 15-29, b4 = 30-49. No rule about the gripper, its state or the time since closing; no sock-specific input.
Problem: the candidate index was never varied in the logs (always the average, of several checkpoints). So the critic is Q(state, executed command segment), and the candidates are only scored with it (V-GPS / IDQL style).

## Critic input
- Action: the next H = 5 commands: 14 arm joints relative to the present pose at steps 1, 3, 5 + open / closed target of both hands at steps 1, 3, 5 (48 numbers). Candidate = the same slice of its plans.
  Gripper widths are turned into open / closed as the controller does (25 / 35 mm, between: as it is).
- State A (current touch): ④'s encoder output (mean image token, joint+torque token, touch token; PCA 32 / 16 / 16 on the training runs), joints, torque (minus first 5 frames), touch per hand
  (finger-on-finger pattern removed, minus first 5 frames: log norm + 4 principal components).
- State B = A + 1 s history per hand: the 5 touch numbers at lags 2, 4, 7, 10 steps and their mean / max / min over the last 10 steps, all minus a causal running reference (exponential mean, 20 steps). Not tied to the gripper.
- State N (ablation, touch removed): encoder features recomputed with the touch frozen at the episode start, no touch numbers. (The candidates still contain ④'s own reaction to touch.)
- No step number. Leakage check: how well the step number can be read from A / B / the history part (held-out runs), and whether Q at step 10 already "knows" the outcome.

## Rewards (touch events + dressing), two settings, both fixed now
held(hand) = from close + 8 of a close labelled grasp by touch until it opens or slips. miss = close labelled empty / none.
- R1 (primary, events): change of the number of held hands (+1 grasp, -1 lost or let go before the end), -0.5 at close + 8 of a miss, +3 when dressed (labels_v2 or demo) at the end = the first moment both hands are open again after
  both held; -0.01 per step (so standing still costs). The end of a dressed run is terminal (the release there costs nothing); other runs end by truncation (no value after the end is assumed to be 0; the last H steps are dropped).
- R2 (secondary): as R1, but a miss costs -0.05 per step while the hand stays closed empty instead of -0.5 once. Reason written down now: re-closes after a miss are mostly empty again in the logs, so under R1 the data may say
  that reopening does not pay. R2 pays for reopening itself and is closer to a hand-written rule; it is reported as such.
Not used: image distance, 1-step arm error. Circularity: touch is in the state and in the reward, so openings are also scored on the closes whose label comes from the person / pictures only.

## Data
Usable runs of the audit, natural only, for training; staged (sock moved) runs only for testing; 100 training demos; the 40 unseen demos only for testing. Demos have no commands: command substitute = pose L steps ahead,
L = the delay that best matches command and achieved pose on robot runs, x .102 / .134 for the demo step (without this the demo "commands" have a lead near 0 = look like the newest plan). Mismatch remains; sensitivity run without demos.
Folds by run: fold 0 = ④'s own 17 runs, folds 1-4 = the other natural runs at random. Every number on a run comes from the critic that did not see it. Staged runs, demos: critic of fold 0.

## Training
IQL: expectile .8, gamma .99 per step, H-step return + gamma^H V(s after H), twin Q (minimum), target rate .005, 2 x 256 units, layer norm, dropout .1, batch 512, lr 3e-4, 20 000 steps, last step used (no choice on test numbers). 3 seeds.
Never queries unseen actions in training. Support: a behaviour model (Gaussian for the arm part, open / closed probabilities) trained on the same runs; a candidate is out of support if its arm distance is above the 99 % point
of held-out logged segments or one of its gripper targets has probability < .01. Out-of-support candidates are masked; if all are, avg is used. Reported: how often, and the results without the mask.
Choice = largest Q.
Counterparts: MC = same network and inputs, supervised regression on the observed discounted return (no bootstrapping, no expectile): "RL adds something" = IQL better than MC. SUP = classifier over the 6 candidates, target = closest to the
executed segment, trained on demos and dressed runs only. RND = random candidate each step. Fixed candidates and the present robot rule (avg + gripper rule) as references.
Positive control: a made-up reward = arm lead of the executed segment; the selector must then pick the candidate with the largest lead (checks code and action sensitivity).

## Tests and acceptance (R1-IQL-A, R1-IQL-B; each in at least 2 of 3 seeds)
1. First natural misses: selected width > 35 mm within 20 steps after the close >= 48/50 (rl_data_audit/open_rules definitions; <= 10 steps also reported).
2. Natural firm holds wrongly opened < 11 % (<= 28 of 276 if all are covered). Present robot rule for comparison: 45/50, 17 %; newest plan 48/50, 11 %.
3. Lag simulation (arm_hold_on_miss/stall.py scheme, unseen test demos, fitted response, ranking only): approaches and pulls reached each >= the present average in the same run.
4. Largest and 95 % arm command step in that simulation and on recorded frames <= the present setting (avg + gripper rule).
5. Not collapsed: no candidate is picked in > 90 % of steps.
6. Self-closing rollout (115 scenes; test 1 starts with a closed hand, so the newest plan looks good there): closes >= 43/45 firm scenes with |median delay| <= 3 steps.
Also reported: staged runs, demos, picks per phase (reach = before the first close; close = close +-5; empty = 3-20 steps after a miss; hold = one hand holds; pull-up = both hold), agreement of the 3 seeds (is the choice signal or noise),
spread of Q over candidates vs spread over seeds, AUC of Q for dressed vs not. Comparisons IQL - MC, B - A by run-level bootstrap (2000) of J = share of misses opened - share of holds wrongly opened, mean over seeds.
Requirement of the owner 「リーチング時は古い予測、空振り時は新しい予測」 = share of old (b3, b4, avg) in reach vs share of new (a0, b1) in empty.
Open loop: after the first deviation from the record the recorded future is not what would happen. Most runs were driven by other models than ④.

## Amendment 1 (~02:53 JST, before any selector number was seen; only value ranges were looked at: out/qcheck_v1.txt, out/diverge.txt)
The first training was broken: IQL values reached 26 while the largest possible return is 3.0. Cause: dropout noise in the critic is read as advantage by the .8 expectile and accumulates over the bootstrapping
(short runs: without dropout, or with expectile .5, values stay in the range of the returns; a clipped target alone still inflates the mean from .0 to .9). Change, for IQL and MC alike: dropout 0, and bootstrapped targets clipped to the range of
returns in the training data. Everything else as written. The first run's scores and models were deleted (never used for a choice); its log is out/v1_diverged/train.log.

## Exploratory addition (~03:04 JST, AFTER seeing out/eval_open.txt; not part of the acceptance, cannot make the design pass)
Seen: with the support mask no candidate is inside in 91 % of the natural steps (19 % on ④'s own runs; there only avg is inside), so the choice collapses to avg; without it the choice is mostly noise (seed agreement .39, chance .20) and
below a random choice in J. To tell apart support, reward and data:
(i) "-low" critics: same method, but the action is described coarsely: size of the arm move of each arm at steps 1, 3, 5 (log norm) + the six gripper targets (12 numbers instead of 48), so candidates are far less out of support.
    Configs R1-IQL-B, R2-IQL-B, R1-MC-B, R2-MC-B, R2-IQL-A, R2-IQL-N, all "-low", no mask, same tests incl. simulations.
(ii) gripper question: at empty steps (3-20 after a miss) and in holds (> 20 steps before their end) only the hand's gripper target of the avg candidate is switched (closed -> open); does Q go up at empties and down in holds? AUC and signs.
(iii) positive control: does the CTRL critic rank the candidates by their arm lead? (iv) step-number leakage of the states. (v) support limit x 3 and x 10.
(iii-b) added after (iii) failed (rank correlation .04): the lead uses the coming recorded motion, which the state does not contain, so it is a poor control. Cleaner control "SIZE": reward = size of the executed arm move at step 1, a function of
the action alone. Two questions: is the code right (does Q rise with the size when the action itself is changed), and does the critic rank ④'s candidates by it.

# Results (2026-12-24 03:30 JST). The design FAILS its acceptance in every seed; RL as trained here does not choose usefully
Run order: extract.py, check_data.py, check_support.py, train.py, qcheck.py, eval_open.py, diag.py, ctrl.py, replay_check.py, lagsim.py, paired.py, selfclose.py, extra.py. Outputs out/*.txt / .csv. cache/ (2 GB) can be rebuilt in ~4 min.
Checks of the code: avg on ④'s own plain runs = the executed command (max .002 deg); fixed avg / newest reproduce the audit (7/50, 32/276; 48/50, 29/276); labels equal to the audit in 721 closes (1 known override);
live selector = stored choices (100 %); robot rule in the self-closing test as before (45/45, 25/25, 1 wrong). Data: 181 natural runs (108,041 steps) + 100 demos; 33 staged runs and 40 demos test only.
| test (bar) | present average | robot rule | newest | R1-IQL-A / B, mask (planned) | R1-IQL-A, no mask | R1-IQL-B, no mask | random |
|---|---|---|---|---|---|---|---|
| 1 first misses opened <= 20 steps (48/50) | 7 | 45 | 48 | 7, 7, 7 / same | 32, 28, 36 | 33, 41, 34 | 47, 49, 47 |
| 2 holds wrongly opened, of 276 (< 11 %) | 32 (12 %) | 48 (17 %) | 29 (11 %) | 32 / 32 | 61, 62, 70 (22-25 %) | 81, 76, 81 (28-29 %) | 87-93 |
| 3 lag simulation, approach / pull reached of 29 (>= 8 / 12) | 8 / 12 | 8 / 12 | 1 / 1 | A 5,4,5 / 8,7,8; B 3,5,5 / 4,7,5 | 8,7,11 / 10,7,5 | 9,11,9 / 7,8,1 | - |
| 4 largest arm command step there, deg (<= 4.1) | 4.1 | 4.1 | 19 | 14-29 | 27-32 | 27-37 | - |
| 5 most used candidate (< 90 %) | - | - | - | 97 % | 26-30 % | 26-28 % | 17 % |
| 6 self-closing: firm scenes closed (43/45), delay | 45, -1 | 45, -1 | 0 | 44-45, -1 | 42-44, 0..+2 | 37-42, +4..+5.5 | - |
With the mask the selector is the average (no candidate inside the logged behaviour in 91 % of steps; on ④'s own runs avg is inside in 81 %, newest 1 %, others 1-16 %); it differs only in the simulation, where it stalls more. Test 6 passes only because of that.
Without the mask: three seeds agree in 39 % of the choices (chance 20 %), J (.34-.54) is below a random choice (.60-.65; random opens often because any open candidate counts) and far below the robot rule (.73).
- **RL vs supervised**: opening J, IQL - MC: R1 A +.03 [-.06, +.13], B +.08 [-.01, +.17]; R2 A -.03 [-.14, +.07], B +.07 [-.01, +.16]. Not shown. Against the classifier SUP: +.04 to +.12, intervals include 0; in the lag simulation the classifier
  picks the newest plan half of the time and stalls (approach 1, 2, 1 of 29; IQL 7-11): reward-based critics do avoid the small-motion trap, both IQL and MC.
- **Touch and history**: touch present vs removed (B - N, no mask) +.13 [+.01, +.25] (R1), +.13 [+.01, +.25] (R2): touch is used. History vs current touch (B - A): +.03 [-.07, +.12], +.05 [-.05, +.14]; -low -.03 [-.11, +.06]. No measurable gain or loss.
- **Requirement old when reaching, new after a miss**: does not emerge in the planned setting (always avg). R1-IQL-B without mask: reach old 49 % / new 32 %, empty old 49 % / new 36 %. Only in the exploratory R2-IQL-B-low: new 27 % in reach -> 58 % in empty, but also 41 % in holds.
  | R2-IQL-B-low, % | avg | newest | 1-4 | 5-14 | 15-29 | 30-49 |
  |---|---|---|---|---|---|---|
  | reach | 16 | 15 | 12 | 17 | 19 | 22 |
  | close | 12 | 22 | 17 | 18 | 14 | 17 |
  | empty | 6 | 36 | 22 | 14 | 9 | 12 |
  | hold | 14 | 24 | 17 | 15 | 12 | 18 |
  | pull-up | 13 | 16 | 11 | 14 | 19 | 27 |
- Exploratory coarse action ("-low", no mask): R2-IQL-B-low opens 46, 44, 43 of 50 but wrongly opens 95, 97, 110 of 276 (34-40 %), closes only 26-32 of 45, approach 8, 7, 9, pull 6, 6, 4. Also fails.
## Why
1. Support (main): the logs always executed the average, so given the state the command is nearly fixed. Candidates lie 11 times (newest) / 3 times (oldest bands) the support limit away on ④'s runs, 14-20 times on the others, because ④'s plans on states
   visited by other models start 2-5 deg from what was sent. Positive control SIZE (reward = size of the executed arm move): Q responds correctly to changes near the logged action, but ranks the six candidates only with r = .3 (coarse action .70-.84).
   So the code learns, but what it says about the candidates is extrapolation. (The first control, arm lead along the coming motion, failed with r = .04; it was badly posed, see iii-b.)
2. Reward / data: under R1 opening after a miss is not rated better than keeping closed (AUC empty vs hold .56-.58, coarse .54), and the logs agree: of 135 re-closes after a miss 21 grasped; runs with a first miss: 2 of 74 dressed.
   With a cost for being closed on nothing (R2) the critic starts to separate (.74, coarse .84; MC .64 / .76), but rates opening as better in 73-80 % of the holds too: opening during a hold is almost never in the data except at the release.
3. Size of the effect: Q differs by ~.1 between candidates and by ~.08 between seeds; most of its variance is over states / time (.6). Choosing per step also makes the arm jump between plans (27-37 deg in the simulation).
Leakage: the step number is partly readable from the state (R2 .42, encoder + joints = progress of the motion; touch now .01, history .05). Q at step 10 already has AUC .67 for dressed: it knows something about the run (model / day / position), so AUC
.90 after the closes is partly that.
Limits: open loop; touch-based reward and labels (with labels from person / pictures only: R1-IQL-B no mask opens 29, 37, 32 misses, robot rule 41, newest 43 -> same ranking); behaviour limits set by a Gaussian model; the lag simulation uses stand-in images (ranking only); one base policy seed.
## Smallest real-robot data collection that would fix the support (DESIGN ONLY, not approved, nothing implemented)
- Present average as default; at random moments (about 30 % of blocks) one other candidate is used for ALL outputs for a block of 10 steps (1 s), drawn with known probabilities; index, probabilities and the full 50-step plans are logged every step.
- Safety: command = candidate, limited to 2 deg per joint from the average and to the present largest step (~4 deg), 3-step blend at both ends of a block; operator at the emergency stop, no person in the robot's reach; first 10 runs = pilot, stop if a step limit is hit often.
- Amount: ~1.4 misses per run in the logs, so 60 runs give ~80 misses, ~25 with a varied choice (rough count, not a power analysis); 40 runs took 3 h 20 min on 12-23, so ~5 h. Then the critic is trained on ④'s own runs only, with the measured index as action (6 values, no extrapolation).
- What it cannot fix: ④ rarely plans a better aimed second grasp (oracle 10/47 = chance), so even a perfect selector gives reopening, not more dressed runs, until the arm's re-aim improves.

# v2: average removed from the candidates, coherence reward (design)
Written 2026-12-24 04:10 JST, BEFORE any v2 choice, score or training was seen. Known beforehand: all v1 results above, and the size range of the coherence term (out_v2/range.txt; no selector involved). Asked by the owner. New files *_v2.py, results in out_v2/; v1 files and out/ unchanged.
**A. Candidates.** "kept" = the 6 of v1; "removed" = a0, b1, b2, b3, b4. The critic never sees the candidate index, so v1's critics are reused for the cells without coherence; only the choice changes. (SUP does depend on it: retrained with 5 as SUP5.)
 Mask: kept -> as v1 (nothing inside: avg). Removed -> no average to fall back on: the least out-of-support candidate, score = max(arm distance / limit, ln p(gripper) / ln .01); <= 1 is the same as "inside".
 In v1 no candidate was inside in 91 % of steps, so "removed, masked" will mostly be this fallback, which is the behaviour model and not RL. Hence a baseline LOS = always the fallback.
**B. Coherence** (paper eq. 5): r_coh(t) = -lam * D_t, D_t = || a_t - succ(a_{t-1}) ||^2, sum over ④'s 18 outputs in ④'s normalised units ((x - action_mean) / action_std; 1 unit = 7-16 deg for the arm joints, 25 mm for the gripper width).
 Each hand has two gripper outputs (width and half width), so a gripper change counts twice. "arm" variant = the 14 arm joints only.
- Candidate k chosen at t-1: succ = the step-t value of the SAME candidate as built at t-1 (for a band: mean of the same plans, one step further). Staying with a candidate costs only what it is changed by new plans.
- Logged steps: succ = executed command(t-1) + (④'s average built at t-1: its value for t minus its value for t-1). On ④'s own runs = the next step of the executed average; on runs of other models only the planned change is ④'s, so the difference between models is not counted as a jump.
  Binary-gripper runs use the target (0 / 50 mm) as the logged command: an opening or closing is a jump there too.
- Markov state / no double counting: the learnt Q(s, a) = task rewards + coherence costs from the NEXT step on; it does not need the previous command, because the next successor is part of a. V(s, u) gets u = the expected successor (relative to the pose, 18 numbers).
  Target of Q: H rewards - lam * sum_{h=1..4} gam^h D_{t+h} + gam^5 V(s_{t+5}, u_{t+5}); V = expectile of Q(s, a) - lam * D_t. At selection: argmax_k Q(s, a_k) - lam * D(a_k, succ of the candidate this selector chose before), exact. The choice is therefore sequential; the first step has no term.
- lam: a change newest <-> average has median D = 1.1, others .2-2.1, 95 % up to 12; staying: .0003-.04; logged steps .002 (99.9 %: 4.7 = gripper). Tested: **.01** (the paper's best), **.03 (main)**, **.1**. Reason for .03: changing at every step would cost about .03 x 1 x 100 steps (gam) = 3 = the reward for a dressed run,
  a large jump (D = 6) .2 = less than a miss (.5) or a grasp (1). .1: one change = the v1 spread of Q over candidates.
**C. Runs.** History variant B, 3 seeds, v1's folds, data, IQL settings and tests. Main = R1-IQL-B in {kept, removed} x {no coherence, lam .03} x {masked, not masked}: 8 cells, each judged by tests 1-6 as in v1 (pass = all, in at least 2 of 3 seeds). Sensitivity: lam .01, .1, and arm-only at all three (not masked); no choice of the best.
 R2-IQL-B and R1-MC-B (supervised) without and with lam .03, not masked.
 Baselines without RL: each fixed candidate, RND5 (random among the 5), SUP5-B, LOS, GREEDY (coherence term only, Q = 0; 18 outputs / arm only; kept / removed), robot rule. GREEDY removed starts at a0, the only candidate at step 0.
**Questions decided now.** (1) Without the average: opening J, holds, simulation versus kept (same critic). (2) Does the term reduce jumps: 95 % and largest arm step on recorded frames and in the simulation, lam .03 vs none; its price: first misses opened, J (run-level bootstrap). 18 outputs vs arm-only shows whether the gripper part suppresses opening.
 (3) What RL adds: IQL + term vs GREEDY and vs MC + term. (4) Phases: old = b3, b4 (+ avg), new = a0, b1. Nothing is added after the results are seen.

# v2 results (2026-12-24 06:05 JST): none of the 8 main cells passes, in any seed
Run order: check_v2.py, train_v2.py, eval_v2.py, replay_check_v2.py, lagsim_v2.py, selfclose_v2.py, table_v2.py; all numbers in out_v2/{eval_open,table,selfclose,lagsim}.txt. Checks: lam 0 = v1's returns; choices without the term = v1's choices;
live selector = stored choices (100 %, 98 rules); v1's lag simulation reproduced exactly. Three values = three seeds.
| rule (R1-IQL-B, not masked unless stated) | first misses opened (48/50) | holds wrongly opened (< 11 %) | approach / pull reached (>= 8 / 12) | 95 % arm step, recorded, deg | largest arm step, simulation (<= 4.1) | closes itself (43/45) |
|---|---|---|---|---|---|---|
| present average | 7 | 12 % | 8 / 12 | 0.7 | 4.1 | 45 |
| robot rule | 45 | 17 % | 8 / 12 | - | 4.1 | 45 |
| newest only | 48 | 11 % | 1 / 1 | 2.4 | 19 | 0 |
| age 1-4 / 5-14 only | 48 / 30 | 42 / 32 % | 1, 2 / 2, 4 | 1.6 / 1.2 | 6.5 / 8.3 | 26 / 43 |
| age 15-29 / 30-49 only | 14 / 8 | 19 / 20 % | 7, 11 / 11, 14 | 1.0 / 0.9 | 23 / 28 (see limits) | 44 / 45 |
| kept, mask (v1) | 7, 7, 7 | 12 % | 3,5,5 / 4,7,5 | 0.8 | 14-29 | 44-45 |
| **removed, mask** | 34, 34, 34 | 28 % | 3,4,4 / 2,3,1 | 4.0 | 10-17 | 34-36 |
| LOS (fallback alone, no RL) | 34 | 28 % | 1 / 2 | 3.9 | 6.8 | 35 |
| kept (v1) | 33, 41, 34 | 29 % | 9,11,9 / 7,8,1 | 5.5 | 27-37 | 37-42 |
| **removed** | 34, 41, 35 | 30 % | 9,10,9 / 8,9,1 | 5.7 | 27-37 | 37-42 |
| kept + coherence .03 | 26, 27, 28 | 28 % | 11,12,9 / 6,5,3 | 4.1 | 18-27 | 41-43 |
| **removed + coherence .03** | 27, 26, 27 | 29 % | 11,11,9 / 6,4,2 | 4.2 | 18-27 | 40-43 |
| removed + .01 / .1 | 31,37,34 / 18,23,23 | 29 / 29 % | 9,10,10 / 5,5,4; 9,8,7 / 3,7,4 | 4.9 / 3.3 | 25-27 / 13-25 | 40-43 / 40-43 |
| removed + arm-only .03 / .1 | 35,38,31 / 32,35,29 | 29 / 28 % | 9,11,9 / 4,6,4; 8,7,8 / 5,7,2 | 4.5 / 3.5 | 22-26 / 13-18 | 37-43 / 38-42 |
| removed + coherence .03, mask | 34, 34, 34 | 28 % | 5,5,4 / 2,2,1 | 4.0 | 10-15 | 34-36 |
| coherence only (GREEDY), kept / removed | 11 / 31 | 19 / 34 % | 8, 12 / 2, 3 | 0.9 / 1.2 | 3.4 / 4.3 | 45 / 32 |
| supervised classifier, 5 candidates | 34, 32, 32 | 30 % | 1,1,1 / 2,3,1 | 4.1 | 13-16 | 34-36 |
| random of the 5 | 47, 48, 47 | 35-37 % | 6 / 9-10 | 11.6 | 41-48 | 44-45 |
- **(1) Without the average.** Not masked: nothing changes (avg was picked in only ~6 % of steps): opening J +.005 [-.011, +.028]. Masked: the selector no longer collapses to the average, but 96 % of its choices are the fallback = the behaviour model; on the recorded frames opening is identical to LOS (difference .000).
  It opens more misses (34 instead of 7) and also far more holds (76 instead of 32 of 276), goes less far in the simulation (pull -.19 of the way [-.31, -.09]) and closes only 34-36 of 45 scenes. The average was the safe default, not the obstacle.
- **(2) Coherence term.** Not masked it does reduce jumps, steadily with lam: 95 % step 5.7 -> 4.9 -> 4.2 -> 3.3 deg (removed); simulation, lam .03: approach -2.7 [-3.7, -1.8], pull -4.1 [-5.8, -2.6] deg. The largest steps stay at 18-27 deg against 4.1 now. Price: first misses opened 37 -> 27 of 50 on average, J -.19 [-.29, -.10] at .03, -.30 at .1;
  wrongly opened holds do not fall. Arm-only at .03: about the same smoothing (4.5), J -.04 [-.10, +.03]; better than 18 outputs by +.15 [+.06, +.26]. So the price comes from the gripper outputs in the term. Progress: approach unchanged, pull (removed) -.10 of the way [-.20, -.01].
  Masked: on recorded frames no effect (choice is the fallback); in the simulation slightly smoother.
- **(3) What RL adds.** vs supervised regression with the same term: J -.06 [-.17, +.05] (removed), -.02 (kept): not shown; in the simulation IQL gets further in approach (+.09 [+.01, +.17]), not in pull. vs GREEDY removed: J -.03 [-.19, +.12], further in the simulation (+.32 / +.12) but with much larger steps;
  vs GREEDY kept: opens more but pull -.25. Every IQL cell is below a random choice (removed: -.15, with the term -.34) and below the robot rule in J. GREEDY hardly ever changes its candidate (< .1 % of steps): alone, the term means "stay with what you have".
- **(4) Phases** (removed, old = 15-49 / new = 0-4, %): no coherence: reach 46 / 34, empty 48 / 37, hold 45 / 35, pull-up 58 / 29. lam .03: reach 46 / 34, empty 47 / 37, hold 46 / 32, pull-up 56 / 30. Old in reach, new after a miss does not emerge. Seeds agree in 41 % (chance 21 %), with the term 41 %.
- R2: 41, 40, 36 opened, 29 % wrong without; 31, 34, 34, 29 % with the term (J -.11 [-.20, -.03]).
**Reading.** The cause is still v1's: the logs contain no varied choice, so Q over the candidates is extrapolation. The coherence term is computed exactly and works as intended, but it can only damp the noise of that choice; it carries no information on when to open. If a coherence reward is kept later, use it on the arm only.
**Limits.** Open loop for the opening numbers. Successors of logged steps are partly ④'s (other models' plans were not logged), and logged costs are near 0, so critics learn little about the cost of switching; most of the effect comes from the exact term at selection. Gripper outputs count twice in the 18-output term, which exaggerates its price.
Fixed 15-29 / 30-49: the large step is the change from the average when these plans first exist (step 15 / 30), not the band itself. lam values are not comparable with the paper's (other action scale, rewards, on-policy training). Simulation: stand-in images, ranking only. No robot test.
