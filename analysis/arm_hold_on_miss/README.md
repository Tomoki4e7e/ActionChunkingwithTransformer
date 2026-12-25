# Do not advance the arm while the grasp is empty: feasibility on recorded data (criteria written 2026-12-23 ~17:00 JST, BEFORE any computation here)
No training, no robot. Open loop: recorded frames only, so it shows what is planned, not what the closed loop does.

## Candidate A: ④ judges, ⑬ moves
Per arm, D = chunk[19] - observed joints (7 joints, rad; 20 steps ahead) of a model's newest plan.
- G1 (primary) = clip(<D4, D13> / <D13, D13>, 0, 1): how much of ⑬'s planned motion ④ agrees with.
- G2 (secondary) = clip(<D4, D4h> / <D4h, D4h>, 0, 1), D4h = ④'s plan on the same frame when the touch of that hand is replaced by the
  mean held touch of the 100 training demos (episode baseline + mean contact while closed with norm >= 1500). Same model on both sides, so it does
  not contain the general ④-⑬ difference.
A's arm plan = x + g (chunk13 - x). ④ and ⑬ are not averaged; g only scales the progress. The gripper comes from ④, and its opening still depends on
the aggregation (needs the current r2 rule or ⑭): A does not solve that.
Constants set by hand: horizon 20 steps, clip range 0-1; for G2 also the 1500 norm and the mean-touch template. No threshold inside the gate.

## Frames
- real first closes of 2026-12-23: 21 empty, 58 grasp (real_m4_m13_1223/out/closes.csv; m13 run 5cm_02 right is a grasp by the image), every 2nd step, k = 0..150 while the hand stays closed.
  REUSED: the same closes were already used by modality_gate/reopen_timing.py, which suggested this candidate. Result = exploratory, no held-out misses.
- dressing on the robot: k > 30 after the later firm close, both hands still closed, runs with both hands firm.
- 40 unseen demos (test + eval), every 2nd step. Not trained on, but used in every earlier model comparison.

## Criteria for A (each gate alone; pursue only if ALL hold)
Per close: median g over k = 6..30. "False hold" = g < 0.5 for >= 5 consecutive steps (0.5 s) while ⑬ plans to move that arm (|D13| rms >= 1 deg).
1. separation miss / grasp: AUC >= .90 over both hands, >= .80 for each hand
2. on misses: median g <= .30, and A's planned motion (rms deg) <= 50 % of ⑬'s
3. on firm grasps (k = 6..30): effective speed sum(g|D13|)/sum|D13| >= .80, and false holds in <= 10 % of closes
4. unseen demos: effective speed >= .80 for each arm, and a false hold >= 1 s in <= 20 % of episodes
5. unseen demos, arm error as in progress_act/evaluate.demos (30 steps, 14 joints): A <= ⑬ + 0.3 deg over all frames and over two-hand frames
Reported without a criterion: robot dressing frames, false-hold durations, dy20 (image motion).

## Candidate B: counterfactual targets (hold + sustained opening): arithmetic only
Real rule: weights exp(-.01 i), i = 0 the oldest of <= 50 plans, BinaryGrippers of rt_control_ACT_xela.py (25 / 35 mm, 3 steps).
Plans from d steps after the close say open (50 mm) for their first L steps, then closed; earlier plans say closed. Outputs: smallest L that opens
at all, delay for each L and d, and the arm travel until the opening when the new plans hold the arm and the older plans are recorded ones
(real_m4_m13_1223/out/replay, left first closes at 10 / 15 cm).
Judged workable without a gripper rule only if the opening comes <= 20 steps after the close with arm travel <= 2.5 deg (④ + r2 on the robot: 10-13 steps, 1-2.3 deg).

# Results (17:20 JST; out/gate.txt, out/arith.txt; posthoc.py was written after seeing gate.txt)
Deviation: 20 misses / 59 grasps instead of 21 / 58 (m13bin 5cm_02 right relabelled as a grasp from the image). analyse.py crashed once on the
demo part (touch not subsampled) and was fixed before any demo number was seen; no criterion was changed.
A FAILS with both gates.
| criterion | G1 (④ vs ⑬) | G2 (④ vs ④ with held touch) |
|---|---|---|
| 1 AUC both / L / R (>= .90, .80, .80) | .73 / .50 / .93 fail | .70 / .72 / .76 fail |
| 2 misses: median g (<= .30), motion vs ⑬ (<= .50) | .01, .02 pass | .36, .24 fail |
| 3 grasps: effective speed (>= .80), false holds (<= 10 %) | .67, 30/59 fail | .73, 27/59 fail |
| 4 demos: speed L / R (>= .80), episodes with a hold >= 1 s (<= 20 %) | .75 / .81, 40/40 fail | .76 / .75, 40/40 fail |
| 5 demos: arm error all / two-hand (⑬ 3.44 / 4.18) | 3.14 / 3.94 pass | 3.06 / 3.90 pass |
Criterion 5 is not informative: scaling ⑬ by any constant lowers this error too, and not moving at all gives 2.84 / 3.85, better than ⑬
(3.44 / 4.18) and ④ (4.99 / 7.00). The gate shuffled in time gives the same value as the gate. So this metric rewards small motion.
B: with plain averaging the newest plans must say open for >= 38 steps; the opening comes 37 + d steps after the close (d = 3: 4.0 s) > 20: FAIL without
a gripper rule. Arm travel until then 1.2-1.5 deg (<= 2.5: ok). Open loop on recorded plans, so real travel may differ.

# Does "newest plan only" (--adoption_length 1, no averaging) stall? (2026-12-23 evening, owner's question; no criteria were fixed beforehand)
- No executed robot run with run.json used it (two runs of 12-23 03:56 / 03:57 were without --execute). Offline selfclose / rollout tests set the joints to the
  command and advance the recorded frames regardless of the arm, so they cannot show a stall.
- lead2.py: demos move 0.19 deg in the first step of the approach (7-joint norm, along the next 20 steps); newest plan's first action leads by 1.48 (④), 0.57 (⑬).
  dyn.py: main joints follow only 11-40 % of the command-observed gap per step, wrist joints 2-9 %.
- stall.py (10 unseen demos, joints only, image of the nearest demo frame, fitted lag): approach reached ens 4/10, raw 0/10, action 5 / 10 0/10 and 1/10,
  play 5 / 10 0/10 and 1/10, mean of the newest 5 / 10 0/10. Even with perfect tracking raw 0/5, ens 3/5.
  The simulation is pessimistic: ens moves on the robot in every run. Only the ranking is meaningful. The first version (search +8 frames) made even ens get stuck
  and was replaced by +40 before the rules were compared.
- ⑬ (same 10 demos, fitted lag): approach / pull reached ens 5/10, 3/10; raw 0/10, 0/10; play 10 1/10, 0/10. ④ pull: ens 4/10, raw 1/10, the others 1-2/10.
