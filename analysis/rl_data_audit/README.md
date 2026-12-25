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

# Labels v2 (definitions written 2026-12-24 01:2x JST, before any run was judged; only three already labelled 12-23 runs were viewed to write them)
Target: the 92 executed, natural (not staged), post-joint_6-fix runs with label_src none (91 + one of 131 steps, reported separately). Script label_sheets.py.
Outcome, judged over the whole run, best cycle:
- dressed: both hands moved the sock edge up the leg to / beyond the top of the picture and the edge is there on both sides after release or at the end. Heel barely passed still counts (as the human did).
- both_held: both hands had cloth at the same time (edge moves with both) but not dressed: slipped, stopped, or edge clearly left low on one side.
- right_only / left_only (picture side = robot hand side as in the 12-23 labels: left arm is left in the picture): only that hand ever had cloth, pulled or not. fail: no hand held cloth.
- unclear: the pictures do not decide dressed vs not dressed. completed = (dressed); unclear = missing.
confidence low = I would not bet 9:1 on completed vs not. The grasp classes below 'dressed' are less certain than 'completed'.
Reconciling: 12-16 human star/double circle/circle/triangle/cross = dressed/both_held/right_only/left_only/fail (hand judged by a person beside the robot, heel visible). 12-23 yes = dressed; 'part' and 'no' carry no grasp class, so it is derived from L1/R1 + note: firm+miss or firm+none -> left_only; miss+firm -> right_only; shallow counts as held -> both_held with a held other hand;
a later cycle with both holding -> both_held; miss+miss without a later grasp -> fail, with a later one-hand pull -> that hand. The original yes/part/no stays in the note. Only 'completed' is the same quantity in both schemes.
Blinding: sheets show frames at fixed steps (0, 30, .., 600, then every 60, last), shuffled ids, no name, gripper state, step or touch. Not blind to: my knowledge of the overall 12-16 rate, run length, sock position. Zoom = more frames of the same id. I do not look at closes/touch before all are written.
Validation: 20 random human-labelled runs mixed with 10 unlabelled in batch A, judged first. Pass = completed agrees in >= 17/20 (unclear counts as disagreement). Otherwise stop.

# Opening rules without RL (definitions written before computing; the oracle numbers above were known, so NOT blind to 12-23 runs up to 60 steps after a close)
Question: open after an empty grasp, keep closed on a firm one. ④'s plans on recorded frames (open loop). Script open_rules.py.
Units: closes of closes_all.csv (width < 25 mm until > 35 mm), after the joint_6 fix, binary gripper runs. miss = touch label empty/none, firm = grasp; light/short are left out. m13bin_normal_5cm_02 R1 = firm (image). So truth is touch-based, except where images say otherwise.
Groups, never pooled: first natural misses (n = 1), repeated natural misses (n >= 2), staged runs (sock moved on purpose), natural firm (all n), staged firm, unseen demos (40).
Extra plans needed: earlier real plans covered only 62 steps after a first miss for the 12-15..12-20 runs and no staged run. infer_holds.py adds close-50 .. open+10 for every close -> cache_holds/ (nothing overwritten).
Rules, decision at step t >= close+3, open = width > 35 mm: (a) average of the last 50 plans, exp(-.01 i), oldest heaviest; (b) the controller's own code (ChunkPolicy, gripper weight 1, fade 10), started fresh 49 steps before each close and fed the recorded state;
(c) newest plan, its first step; (d) of the plans made at step >= close+3, the share that says open for t is >= theta, with at least m such plans. theta .3 .4 .5 .6 .7 .8 .9 1; m 3 5 8 12. Only (d) is tuned.
Metrics. Miss: decided within 10 / 20 steps, median delay. If the recorded hand opened earlier than that and the rule had not, the miss is censored: reported as excluded and as failure (lower bound). 
Firm: end of holding H = recorded opening, or slip onset (slip_diagnosis/events.csv) if earlier, or end of the record. Wrong = first decision earlier than H-20. Reported within 60 steps and over the whole hold, and per grasp.
Intended release: holds that end by a recorded opening: decided in [H-20, H-1] (before seeing the hand open), delay; decisions at >= H see an open hand and are counted as 'only after'. Without wrong opening before.
Choice of (theta, m): maximise J = share of first natural misses opened within 20 steps (censored = failure) - share of natural firm holds wrongly opened over the whole hold; ties: smaller median delay, then larger theta, then larger m.
Splits by run: S1 choose on 12-23, test on 12-15..12-20; S2 choose on 12-15 + 12-16, test on 12-20 + 12-23; S3 5-fold run-grouped CV on all natural runs. Staged runs and demos are never used for choosing.
'(d) beats' = in S3 held-out folds, paired run-level bootstrap (4000) of J(d)-J(b) and J(d)-J(c) has a 95% interval above 0, and demo wrong openings are not more. Otherwise: not shown.

# Labels v2: results (2026-12-24)
Validation: 20 random human-labelled runs, completed vs not 20/20 (exact 95% lower bound 83%); 5 classes 17/20 (three human both_held read as one-hand: 'both_held' is not reliable from the sheets). label_judged_A/B.txt = raw judgements, labels_v2.py -> out/labels_v2.csv (182 runs).
| source | n | dressed | both_held | right_only | left_only | fail | unclear |
|---|---|---|---|---|---|---|---|
| human (12-16) | 50 | 33 | 6 | 6 | 5 | 0 | 0 |
| image_judged_1223 | 40 | 21 | 4 | 3 | 10 | 2 | 0 |
| image_judged_new | 92 | 37 | 6 | 9 | 18 | 21 | 1 |
| all | 182 | 91 | 16 | 18 | 33 | 23 | 1 |
image_judged_new: 82 high, 10 low. New set by date: 12-15 18/64 dressed (binary runs 10/21, others 8/43), 12-16 10/11, 12-20 9/17 (1 unclear). The 131-step run eval_ss16kbin_normal_7.5cm_04 is in the table (fail) and can be dropped.
Check against touch (looked at afterwards): new runs whose two first closes are firm: 34 dressed, 4 both_held, 1 unclear of 39; with a first miss: 2 dressed of 47. The 15-run set of 12-15 gives 9/15 dressed; an earlier touch-based count said 8/15 two-handed holds.
Of the 8 OFF16K runs of 12-20 that were not completed, 5 held with both hands and did not finish (stall or slip), 2 failed, 1 is unclear.
Limits: one reader (me), no second human; I knew the 12-16 rate; validation only covers 12-16 runs, where both_held was already misread.

# Touch history as an input of a selector: information check (Task 3; design)
Honest order: a quick first look (touch_history.py: single touch frame vs history, first closes, k 1-25) was run BEFORE this design; it showed AUC .97 vs .97-.975 at k 6-20. The design below adds the controls, inputs and splits, and was written before touch_history2.py was run.
Question: at a fixed time k = 3, 5, 10, 20 steps after a close (width < 25 mm; 0.102 s per step), does the touch history tell an empty from a held close better than the touch of that step?
Labels: NOT the automatic ones. Those are computed from touch itself (mean contact of close+8..+23 minus the first 5 frames: norm < NONE_BELOW -> none, cosine to the finger-on-finger pattern > PATTERN_COS -> empty, norm < LIGHT_BELOW -> light, else grasp), so scoring touch on them is circular. Used: the hand-level reading of labels_v2 (human 12-16, pictures 12-23 L1/R1 firm vs miss, pictures new, high confidence only): dressed / both_held -> both hands held; left_only / right_only -> that hand held, the other missed; fail -> both missed. First closes only; for a held hand with several closes the first must last >= 100 steps.
 Main set = human + 12-23; wide set = + new picture labels (one-hand errors possible: 3 of 20 in the validation).
Runs: natural, binary gripper, after the joint_6 fix. A close enters at k only if the hand is still closed at k, both classes at the same k (so 'time since closing' is constant and carries nothing by construction; episode time of the close is given instead as a control).
Signals: observed_* of the runs = already smoothed causally by the controller (StateFilter); finger-on-finger pattern removed as in ④ (EmptyPattern, both.npz). Without the removal is reported as a side line.
Inputs per hand (own model per hand): 1 touch now; 2 touch now minus mean of close-8..close-3; 3a / 3b history of 2 over the last 10 / 20 steps; 4 episode time; 5 width + finger effort now; 3b+5; 6 share of ④'s plans made since the close that say open (needs plans, no fit). Touch = log norm + 4 principal components (fitted on the training folds); history = now, mean, max, min, last - first of these.
Model: L2 logistic regression (C = 1, standardised); one small MLP (8 units) on 3b as a check. Splits: 5-fold by run, and leave one date out. AUC = within-hand pairs, averaged over the hands by pair count. Detected at 2 % wrong opening = threshold per hand on the held closes of the held-out predictions (about 1-2 closes, so coarse).
Criterion 'history helps': run-level bootstrap (1000) 95 % interval of AUC(3b) - AUC(2) above 0 at k = 5 or 10 on the main set, and the same sign on the wide set.
Slips: the 19 detected real slips are defined by a touch drop, so detecting them after the fact with touch is circular. Only the time BEFORE is tested: 5 steps before the onset vs firm holds without slip at the same time since the close. Shallow grasps: 4 labelled, counts only.

# Opening rules without RL: results (2026-12-24; open_rules.py, open_rules_eval.py, open_rules_check.py -> out/open_rules_*.txt / .csv)
Open loop on recorded frames. The plans are ④'s, but most states were visited by OTHER models (SS16K, OFF16K, ⑬; only 17 of 138 natural runs are ④'s own). After the first deviation from the record the recorded future is not what would happen. 138 natural runs: 50 first misses, 100 repeated, 276 firm holds. (d) thresholds from held-out folds (theta .3-.4, m 3).
| rule | first misses <=10 / <=20 steps | median delay | repeated <=20 | firm wrongly opened <=60 steps | whole hold | staged first / repeated <=20 | demos: firm wrongly opened |
|---|---|---|---|---|---|---|---|
| a plain average | 6 / 7 of 50 (14 %) | 161 | 20/100 | 17/276 | 32/276 (12 %) | 0/23, 0/64 | 17/98 |
| b average + fade (robot) | 35 / 45 of 50 (90 % [81, 98]) | 7 | 95/100 | 23/276 | 48/276 (17 % [13, 22]) | 17/23, 49/64 | 21/98 |
| c newest plan | 42 / 48 of 50 (96 % [90, 100]) | 3 | 97/100 | 10/276 | 29/276 (11 % [7, 14]) | 21/23, 61/64 | 4/98 |
| d share of post-close plans (held out) | 32 / 37 of 50 (74 % [61, 86]) | 5.5 | 93/100 | 7/276 | 35/276 (13 % [9, 17]) | 15/23, 46/64 (.3, 3) | 6/98 (.3, 3) |
J (first misses opened - firm wrongly opened): a .02, b .73 [.63, .81], c .86 [.78, .92], d .61 [.47, .74]. d - b = -.11 [-.24, -.01], d - c = -.24 [-.38, -.12]. **(d) does not beat (b) or (c); it is worse than both.** Same in S1 (d .56, b .72, c .90) and S2 (d .74, b .78, c .82).
Intended release (recorded opening, no wrong opening before) decided before the hand opened: a 145/182, b 149/171, c 175/183, d 159/174, median 6 / 6 / 2 / 9 steps ahead. Demos: a 2/81, b 35/77, c 64/94, d 16/92 (the rest only after or never).
Check added afterwards: 17 of the 48 wrong openings of b (and 17 of its 21 in demos) are at <= 8 steps after the close: ④'s average had not closed yet when the other model / the person had. Counting only later ones: b 31/276 (11 %), c 26/276 (9 %), J(c) - J(b) then mostly rests on the misses.
c looks best here ONLY because the test starts with a closed hand. On the robot the newest plan alone closes late or not at all and stalls (analysis/modality_gate); this table does not support switching to it.
AUC of the open share (k 5-20): the earlier .96 (narrow data) holds on more data: natural first closes .97 (50 vs 224), repeated .95, staged .96, demos .92, ④'s own runs .91 (6 misses only). But a good AUC over 15 steps is not a good online rule: the median share on first misses is only .32 against .00.
**Bar for a learned selector** (same data, held out by run): first misses opened within 20 steps >= 48/50 and within 10 steps >= 42/50, repeated >= 97/100, staged >= 21/23, firm wrongly opened < 29/276 over the hold and <= 10/276 within 60 steps, <= 4/98 in demos, release before the hand opens >= 175/183; paired run-level interval of J minus J(c) above 0. Only the wrong openings leave room, so opening alone is a weak reason to train a selector; re-aiming is not measured here.

# Touch history: results (2026-12-24; touch_history2.py -> out/touch_history2.txt / .csv)
Labels from the person / pictures, first closes: main 29 empty / 140 held, wide 46 / 208. They agree with the automatic touch labels in 249/254. AUC, 5-fold by run, main set [95 %]; found = empty closes at 2 % wrong openings (2 held closes per hand at most, coarse):
| input | k = 3 | k = 5 | k = 10 | k = 20 |
|---|---|---|---|---|
| touch now | .97, 28/29 | .99, 29/29 | .99, 27/28 | .99, 27/27 |
| touch now - before closing | .97, 26/29 | .99, 28/29 | .99, 28/28 | .99, 25/27 |
| history 1 s | .97, 26/29 | .99, 28/29 | .99, 28/28 | .99, 26/27 |
| history 2 s | .97, 26/29 | .99, 28/29 | .99, 28/28 | .99, 27/27 |
| episode time (control) | .47 | .47 | .50 | .53 |
| width + finger effort | .96, 13/29 | .97, 14/29 | .97, 16/28 | .97, 17/27 |
| share of plans saying open | .74, 13/29 | .72, 13/29 | .88, 19/28 | .88, 21/27 |
History 2 s minus current step: k 5 -.001 [-.010, .006], k 10 +.002 [.000, .005] (interval touches 0); wide set and leave-one-date-out: between -.012 and +.006, none clearly above 0. **Criterion not met: history adds nothing measurable for empty vs held, because the current touch already decides it.** Leave-one-date-out AUC .95-.99.
Before a slip (19 slips vs 190 matched holds, 5 steps before the onset): current .84, history .82: no gain, too few to conclude. Shallow grasps: 4, not tested. After a slip the question is circular (slips are defined by a touch drop).
