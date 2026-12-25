# Data audit for offline residual RL / Temporal Action Selection (2026-12-24, exploratory, read-only on existing files)
Run order: inventory.py -> labels_all.py -> distance.py -> infer.py demos -> infer_real.py -> control.py (runs oracle.py). `cache/` = ④'s plans, can be deleted and rebuilt (~30 min, 2 CPU threads).

## Data
- 287 run folders; 284 executed; 215 after the joint_6 fix (12-15); 212 usable (181 natural, 31 staged; 127,287 steps, 3.5 h). Success labels: 50 human (12-16), 40 read from images (12-23), rest none.
- Every executed run holds image, filtered state, averaged prediction and executed command per step. Raw 50-step plans were never saved but are reproducible: max 0.0014 deg over the first 60 steps for each logged checkpoint (⑬: earlier check, real_m4_m13_1223). Demos hold no commands.
- 2-D image distance hand-opening does not separate natural misses from firm grasps (AUC L .53, R .54); it does show staged ones (14-20 px).

## Oracle check (④, open loop, ages 0-49)
- Misses: an open candidate exists within 20 steps in 49/50 first misses (41 runs of ④, ⑬, SS16K, OFF16K) and 22/22 later ones; the newest plan alone 48/50 (within 10: 42/50).
- Firm grasps: some candidate says open in 52/76 (mostly k < 10, from plans made before the close), from plans made after the close 30/76, newest plan 3/76 within 20 steps. Share of post-close plans saying open (k 5-20): AUC .96.
- Re-aim, first misses: best planned re-close >= 3 px nearer to the firm-grasp offset in 10/47, expected by chance 11.2 (same plans, random target direction). Later misses (3 runs of ④ only): 20/20 (chance 7.3), error ~15 -> ~9 px at best (18 of them, 2 runs), while the executed closes stay in place.
- Held-out human regrasps (18 pairs, 12 demos): best plan nearer to the human pose than staying at the miss pose 7/18; within 1.5 deg 1/18.
- Unseen demos (40, 11,133 steps), arm error 1 step ahead: oracle 3.82, newest 4.48, average 5.03, random 5.36, oldest 5.95, hold still 0.30 deg. Spread of candidates 2.3 deg (std). The oracle knows the answer, so a learned selector is below it.
Limits: open loop; the candidates follow recorded states; hand position = linear joint-to-pixel fit, no depth; the target offset itself scatters by ~5 px; 12-23 labels read by Claude.
