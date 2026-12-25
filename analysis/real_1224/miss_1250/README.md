# Why did the right hand miss first in 10/10 runs at 12.5 cm by day (19:16-19:50) and in 2/8 in the evening (22:08-22:38)? (2026-12-24, read-only)
Short answer: not fully explained. The one clear difference is how far the sock was pulled on; it does not explain the misses by itself.
About 95 features (79 in compare.py + about 16 in rim.py / strat.py); rim.py was made AFTER looking at the pictures. Holm-corrected p in compare.txt. Fisher: 10/10 v 2/8 p .0015, v the 4 OLD runs p .011; the contrast was picked because it stood out.

Same in both sessions: checkpoint and arguments, commands reproduced from the inputs by the same code (.002 deg), start joints (< .4 deg), touch baseline, torque, image interval. Two controller stops only in day 12.5cm_01. Time since robot start is not logged.
Different at the start:
- Opening: left end 26.4 px (25.4-27.3) by day, 30.3 (28.6-33.2) in the evening, no overlap (Holm p .03); right end 23.7 v 26.6. On the day's own 10 -> 12.5 cm scale about 1-2 cm less pulled on (roughly 'day 10.5-11 cm'). Mannequin/sock position sideways: no difference.
- Light (floor blue +4 levels) and picture shift (<= .6 px): fully separate too, but swapping the colour changes the plan by 0.0 mm.
Demos at 12.5 cm: day runs lie INSIDE their opening range (left end 10/10, right end 10/10), evening runs 1/8 and 6/8. So 'outside the training range' is not the reason.
Against opening height as the cause: day 10 cm runs with the evening's height missed 5/8 (evening 2/8, not significant); 15 cm by day, pulled on further and recorded 4 min later on the same robot, missed 1/10. This also speaks against warm-up, light or touch drift.
Hand: paths equal until about 20 steps before the close; then the evening hand is about 10 mm further back and closes 7 mm further back (p .32) and 12 mm more to the outside (p .01, Holm .7). Relative to the opening in the picture there is no difference (rely 15.6 v 16.9 px).
Swaps (swap.py, probing only): picture -3 to -7 mm, left arm -3 to -5 mm along the leg towards the evening; torque and touch push the other way (+2 to +10); touch also moves the plan 11 mm outward at 30 steps before. No single input carries it.
Cuff (exploratory): its right end hangs > 8 px lower than the middle in 6/10 day runs, 0/8 evening (p .013), 2/10 at 15 cm (both held). 4 day misses do not have it. A lead, not an explanation.
Within 5 / 7.5 / 10 cm: start pictures do not separate misses (AUC .56-.63). The hand's place at the close does: further up the leg (x AUC .79, p .004), closer to the opening in the picture (rely AUC .20, p .002).
Consequence: the daytime 12.5 cm runs were not the same condition as the evening runs, so 'NEW v daytime' in ../../arm_agg_weight/results_1224 is confounded.
Files: feats.py, compare.py, crops.py, rim.py, strat.py, swap.py, near.py and their outputs.
