# Newer plans weigh more in the average of both arms (④, robot trial prepared 2026-12-24)
Owner chose on a decision card: "腕の平均で新しい予測を重くし、m4で数回試します". The gripper part stays (--gripper-agg-weight 1, fade 10). K: weight of a plan of age a = exp(-K a), the same at every moment.

## 1 How K is chosen (written before sim.py was run)
Known: earlier "+3 mm" result = K .1, right arm only, perfect tracking, recorded pictures. Earlier stall simulation (10 demos; approach, pull reached): today 4,4; K .02 3,4; .05 3,4; .1 1,3; .2 0,2.
Take the LARGEST K of 0 .02 .03 .05 .07 .1 that satisfies all, else the smallest K that at least halves the rise, else report that none is safe enough:
 a. stall simulation on all test demos: approach and pull each at most 10 % of the demos below today's setting
 b. recorded runs, robot response fitted (sim.py): position of the right hand at the first right close within 5 mm of today's setting (median over runs), at each sock position within 8 mm; same for the left hand
 c. after a true grasp of the right hand: pull-up within 5 s at least 70 % of today's
 d. largest command change per step (99.9 %) not above today's
 e. rise while closed on nothing at least halved in the failed runs

## 2 Result of the choice (2026-12-24, out/sim.txt, out/stall.log, out/check_program.txt)
| K | rise at reopening after a miss, failed runs (mm) | at the next close | first right close: median / worst position (mm) | pull-up 2.5 s / 5 s (% of today) | stall sim, approach / pull of 29 | largest command change (deg/step, recorded plans 99.9 %) |
|---|---|---|---|---|---|---|
| today | +17.3 | +20.3 | 0 | 100 / 100 | 8 / 12 | 3.01 |
| 0 | +15.3 | +20.1 | +0.3 / 1.1 | 98 / 99 | 7 / 11 | 2.47 |
| .02 | +11.0 | +19.6 | +1.3 / +3.8 | 92 / 98 | 6 / 10 | - |
| .03 | +8.9 | +19.4 | +2.0 / +5.2 | 89 / 98 | 6 / 9 | 1.98 |
| **.05** | **+4.9** | +19.1 | +3.6 / +7.8 (left 8.2) | 83 / 97 | 6 / 8 | 2.03 |
| .07 | +1.5 | +18.8 | +5.2 / +10.0 | 77 / 96 | 4 / 5 | - |
| .1 | -2.5 | +18.7 | +7.6 / +14.2 | 69 / 95 | 2 / 3 | 2.43 |
No K meets all rules: .02 and .03 do not halve the rise, .05 fails a (pull 8 against 12: 4 demos, limit 2.9) and b (left 8.2, limit 8). By the fallback rule K = .05.
Risk: at 5-10 cm the right hand arrives ~7-8 mm further UP the leg at the first close (slower response), the direction of the misses; at 12.5 / 15 cm 3-6 mm further back.
The next close does not change in the simulation, but the pictures there are recorded ones. Only the robot can tell.
Earlier robot runs with another weight: only 6 (12-15, SS16K, not binary, --temporal-agg-weight -0.05 for arms AND grippers): 1/6 dressed against 3/6 with .01. All other runs .01. "ss16kbin_weight-0.05" runs were really .01.

## 3 Trial plan and criteria (fixed 2026-12-24, before any trial)
Program src/rt_control_ACT_armagg.py for both settings (without the option identical to rt_control_ACT_xela.py). NEW = --arm-agg-weight 0.05, OLD = without it. Mannequin only.
12 runs, order: 12.5 old, 12.5 new, 7.5 new, 7.5 old, 12.5 new, 12.5 old, 12.5 old, 12.5 new, 7.5 old, 7.5 new, 12.5 new, 12.5 old.
Primary, runs with a right first miss (joints, x up the leg, from the first miss): (1) rise at the first reopening, (2) position at the next close. OLD = same-day runs, second comparison with the 10 runs of 12-24 at 12.5 cm.
 "The rise is suppressed": (1) NEW - OLD <= -8 mm. "It helps the regrasp": also (2) NEW - OLD <= -5 mm. Both reported with trial bootstrap intervals; per run values shown.
 Next (clarified 21:58 JST, before any trial; the first wording contradicted itself for small changes of (2)): (1) fails -> stop. (1) holds and mean (2) NEW - OLD >= 0 -> stop, averaging does not solve it. (1) holds, (2) < 0 and no harm -> 10 cm, 3 + 3.
Harm (stop using NEW): at 7.5 cm a NEW run fails while both OLD succeed, twice left first misses in NEW, or the arms stand still >= 5 s before the task is done in 2 NEW runs that OLD does not show.
Secondary, no conclusion possible: regrasp and dressing success (owner's labels).
Size: 12.5 cm on 12-24 rise mean 7.6, sd 8.9 mm (10 runs). With 4 NEW against 4 + 10 OLD a true change of -11 mm is seen in roughly 60 % of such experiments; success rates cannot be compared.

Procedure for the robot (Japanese): docs/real_robot_arm_agg_weight.md
