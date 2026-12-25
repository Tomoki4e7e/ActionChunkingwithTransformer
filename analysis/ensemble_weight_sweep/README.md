# ④: can another temporal-ensemble weight alone (same for arm and grippers, no --gripper-agg-*) bring out the reopening after a miss?
Evaluation only, CPU, ④ epoch 16000, 2026-12-23 evening. Weight of a plan of age a: exp(-a/tau) (tau = 1/|k|, --temporal-agg-weight -1/tau); k = 0 uniform; k = .01 = today's.
Already known before this file (NOT blind): modality_gate/out/agg_compare.txt (raw, tau 2, tau 5, newest 3 / 5, ref) and an open-loop pass over today's
closes (../arm_hold_on_miss/weights.py, out/weights.csv) done at 19:30. Computed after writing it: closed-loop sweep and demos for the other tau, lag simulation for k<0.
Tests: 1 self-closing rollout (45 firm, 45 synthetic misses, 25 earlier real misses; perfect tracking), 2 unseen demos open loop, 3 lag simulation (10 demos, arm only).
A weight is worth a robot trial if: closes >= 44/45, 44/45, 24/25 with |median delay| <= 5 steps; opens >= 38/45 synthetic and >= 20/25 real; firm wrong opens <= 2/45;
demo wrong openings <= ref's 13; lag simulation approach and pull not below k = .01 (4/10, 4/10) by more than 1. Median opening time and arm step are reported.
k = 0 and tau 1 were dropped from the closed loop to save time (they lie between / outside the others and are in weights.csv as k = 0; tau 2 and raw are in agg_compare.txt).
Limits: one seed, scenes reused many times, image frozen after the close. Opening is not a successful regrasp.

# Result (20:25 JST): NO weight passes (out/summary.txt; lag simulation ../arm_hold_on_miss/out/weights.log)
closed = own close <= 20 steps after the recorded one, of 45 firm / 45 synthetic / 25 real scenes; opens = later reopening.
| k (tau) | closed | opens synthetic / real | median delay of close | demo wrong opens | lag sim approach / pull |
|---|---|---|---|---|---|
| .01 | 45 / 45 / 25 | 1 / 0 | -1 | 0 | 4, 4 |
| -.02 (50) | 44 / 44 / 24 | 0 / 1 | 0 | 1 | 3, 4 |
| -.05 (20) | 44 / 44 / 22 | 1 / 2 | 3 | 2 | 3, 4 |
| -.1 (10) | 42 / 42 / 18 | 15 / 2 | 6 | 2 | 1, 3 |
| -.14 (7) | 36 / 36 / 15 | 22 / 3 | 8 | 2 | - |
| -.2 (5) | 28 / 28 / 13 | 21 / 7 | 12 | 3 | 0, 2 |
| -.33 (3) | 14 / 14 / 10 | 14 / 8 | 21 | 7 | - |
| ref (.01 + gripper rule) | 45 / 45 / 25 | 45 / 25 | -1 | 13 | arm as .01 except after a reopening |
Started ~10 min late: my waiting loop matched its own command line (pgrep).
