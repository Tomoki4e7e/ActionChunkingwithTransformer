# Robot trials of the arm-averaging weight, 2026-12-24 22:08-22:38 JST (12 runs; read-only on logs)
NEW = --arm-agg-weight 0.05, OLD = without. Criteria fixed before the trials: ../README.md section 3.
Records: 12 runs in the planned order, no image gap > .15 s. Every logged arm command is reproduced within .002 deg with the setting in run.json and not with the other one (replay12.py). No saved dry run found.
Success is judged from images by Claude (not the owner's labels). Sheets were coded, but run lengths and closes had been seen before, so not fully blind.

| run | right first close | dressed | note |
|---|---|---|---|
| old 12.5_01 | grasp | yes | |
| new 12.5_01 | grasp | yes | |
| new 7.5_01 | grasp | yes | |
| old 7.5_01 | grasp | yes | |
| new 12.5_02 | empty | yes | regrasped at the 2nd close |
| old 12.5_02 | empty | no | 2nd close (steps 218-537) seems to touch the hem, labelled empty by touch; empty to the end |
| old 12.5_03 | grasp | ? | sock slips from the left hand at about step 230-250, opening ends slanted |
| new 12.5_03 | grasp | yes | |
| old 7.5_02 | grasp | yes | |
| new 7.5_02 | empty | no | 11 empty closes; sock comes off the heel at steps 205-240 |
| new 12.5_04 | grasp | yes | held 754 steps |
| old 12.5_04 | grasp | yes | held 617 steps, hands come back after dressing |

Primary (right first miss: NEW 2, OLD 1):
1. Rise while closed empty: NEW -8.7 / -9.4 mm, OLD +10.6, daytime 12.5 cm +7.6 (n 10). 12.5 cm only: -19.3 same evening (n 1 v 1), -16.3 [-21.7,-11.4] v daytime. Met (<= -8).
2. Next close: NEW -7.4 / -10.8, OLD -9.0, daytime -0.7. 12.5 cm only: +1.5 same evening (n 1 v 1), -6.7 [-13.8,-0.6] v daytime. OLD was defined as the same-evening runs: >= 0, not met.
Harm rule: at 7.5 cm one NEW run failed and both OLD succeeded: met. No left first miss. No 5 s window with both hands within 10 mm (still.py).
Verdict by the rule: stop using NEW, no 10 cm trials. n is far too small to say that NEW is worse in general.

Why (trace.csv, one run each): NEW does remove the rise. In OLD the hand also comes back once the gripper is open (+17.6 -> -14.7 mm in about 20 steps), so the next close ends at the same place.
In new 7.5_02 the hand followed the newest plans further back (-46 mm at step 226) while closing repeatedly, the sock slid towards the toes, then the hand swung to +50 mm. On these recorded inputs OLD weights give a similar command there, so it is not shown that NEW caused it.
At 7.5 cm the first right close is at the same height in the miss (418.5 mm) and the 3 grasps (416.1-418.6): that miss is not explained by height.
The predicted 7-8 mm higher first close at 7.5 cm did not appear (NEW 416.1, 418.5; OLD 418.6, 416.3).

Files: analyse.py (out_rerun.txt, closes.csv, first.csv), still.py, replay12.py (replay12.txt, trace.csv), sheets.py, judge_blind.csv (S11 '?'), key.csv, z_*.jpg close-ups.
