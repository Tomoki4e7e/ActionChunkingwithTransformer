# How could ④-type policies produce re-aimed plans after an empty grasp? Design study
Definitions and criteria written 2026-12-24 ~15:10 JST, before any script in this folder was run. No robot, no ACT training, no change to existing files. Model: ④ (off_nogeom_noattn, 16k), one seed.
px = image position of a hand from its joints through the linear fit scene_shift_fit.npz (J, b); K = joint change for an image shift. Opening = centre / hand's end of the sock edge (regrasp_attention/opening.py). y = along the leg (vertical), x = lateral.
Lead = steps until that hand closes (width < 25 mm). Demo step .134 s, robot step .102 s.

## A Follow slope (slope.py): change of ④'s planned hand position at the closing step / displacement of the sock. 1 = follows, 0 = ignores
40 unseen demos (test + eval), edited with src/scene_shift.py (the same editor as in training, so an optimistic test: the artefacts are familiar). Leads 45 30 20 10 5 1 before the first firm close; and with the hand OPEN again after an empty close, before the next firm close (regrasp demos).
Shifts y +-8 +-16, x +-6 +-12 (training range: x +-6.3, y +-23.2). Slope per case = least squares through 0; median over cases, 95 % interval from resampling demos.
Conditions: full (image + the holding hand's joints moved, as in training) / image only / state only / touch neutral (own episode baseline) / arm state hidden (token zeroed, as in the 30 % dropout) / both hidden / own hand moved in the state only (does the plan copy the current hand pose?).
Reading: 'follows' >= .7, 'weak' < .5. 'Blocked by X' = hiding X raises the slope by >= .2 with an interval above 0.
## B Real images (real_slope.py)
Regression over robot runs (after the joint_6 fix), hand and lead: planned hand position at the closing step ~ a * opening + b * current hand position + const, run-level bootstrap. Staged runs (sock moved 14-16 px) separate opening from hand. Same regression with the demos' true closing position as reference.
## C Training support (support.py): train frames with an open hand near its closing position, by lead and offset; share of samples that plan() of scene_shift.py really shifts, by lead.
## D Direction after a natural miss (direction.py)
Targets: natural robot misses whose next close of that hand is firm (21) and held-out human miss -> firm pairs (18, 12 demos); separately and pooled. Inputs: image offset at the miss, touch pattern after the close, arm joints, ④'s pooled image features, all. Ridge, leave one run out, score = mean cosine between predicted and real move and squared error against (i) no move (ii) the mean move of the other runs.
A signal 'tells the direction' if its cosine beats 95 % of 1000 permutations of the targets within hand AND the error is below (ii). Five inputs are tried, so p < .01 is needed for one alone.
Also: does moving further between closes go with success (all natural miss -> next close pairs)? Share of the joint change that the image plane cannot show: |dq - K J dq| / |dq|.
Miss types: large 2-D offset = farther from the firm offset than 95 % of firm grasps of that hand.
## E Cheap test of the corrective designs (probe.py): frozen ④ backbone + small head -> remaining image move of the free hand until its close
Inputs: crop around the hand, and the whole image, each with / without joints; joints only as the baseline. Training: 100 train demos, leads 0-30; once without and once with shifted scenes, near contact included.
Passes only if all hold: (1) shifted unseen demos at leads <= 5: slope >= .7 (2) robot frames, moved sock: slope against the measured offset >= .5 with an interval above 0 (3) human regrasps, hand open after the miss: nearer to the next closing position than staying, and than joints only, both intervals above 0.
(1) without (2) = learns the editing, not the sock. (1)+(2) without (3) = only large displacements can be corrected.

# Results (2026-12-24)
Runs: 100 train / 40 unseen demos, 215 robot runs after the joint_6 fix. One seed of ④; heads averaged over 3 seeds. compare.py was added after seeing A and E.
## Earlier attempts
| attempt | result | why it fails |
|---|---|---|
| rollouts of real empty closes (reaim_diagnosis) | hand goes back in 3/25, toward the opening 1-2/25 | train split holds about one empty-close-and-re-aim demo |
| + 6 regrasp demos ⑨⑩ (regrasp_folds) | held-out direction cos .24 -> .28, interval spans 0; trained ones .84/.74 | memorised |
| next-contact goal from ④ features (next_contact) | image not better than pose only (-.07) | direction not in the features |
| same with OFF16K / DINOv2 features | image never beats pose only after a miss | not a matter of features |
| go back to the pose before the close (RETURN) | fires in 18/25, re-closes 4-5 px from plain ④, nearer 8 -> 9 of 25 | same plan from the same scene |
| tactile dropout ⑥, tokens ⑤ (progress_act) | re-aim gains came with firm-grasp false opens 39/45, 30/45 | rollout artefact / touch ignored |
| best of ④'s 50 cached plans (rl_data_audit) | >= 3 px nearer in 10/47 first misses, chance 11.2; human regrasps 1/18 within 1.5 deg | no good candidate exists |
| image tracking after a miss (regrasp_attention) | opening read-out 7-9 px after a miss (3-4 at the first approach) | plan follows vertically only |
## A Follow slope on shifted unseen demos (36 left / 35 right first closes; out/slope.txt)
| vertical | 45 | 30 | 20 | 10 | 5 | 1 steps before |
|---|---|---|---|---|---|---|
| left, first | .62 | .58 | .50 | .42 | .34 | .36 |
| right, first | 1.12 | .98 | .95 | .77 | .67 | .54 |
| left, reopened (4-6 cases) | .80 | .82 | .54 | .48 | .38 | .37 |
| right, reopened (2-8 cases) | 1.09 | 1.00 | 1.03 | .77 | .66 | .49 |
Lateral: .05-.16 at first closes, -.02-.19 when reopened, at every lead. So the miss itself does not remove the following: it fades with the time to the close, and lateral following is missing from the start.
For the right hand part of it comes from the left arm's joints (image only .36-.80). Nothing 'blocks' by the README rule: hiding arm state, touch or both changes the vertical slope at leads <= 10 by -.25 to +.09.
## B Robot images: coefficient of the opening, leads 5 / 1: left .16 / .15, right .24 / .23; reopened left .21 / .22, right .11 / .13; current hand position .56-.86. Lateral not above 0. Opening noise lowers these numbers, so they are lower bounds.
## C Training gap is real: with lead < 10 the shift is never applied (0 %, plan() returns None if ANY free hand closes within 9 frames), so 27 % of the frames within 5 px of the closing position are eligible. Lateral range +-6.3 px is about the size of the whole-image jitter (+-4.9 px), whose label stays fixed. Open hand after a non-firm close: 96 train frames, 2 cases.
## D Direction: no signal passes. Robot successes (21 pairs, 20 runs): offset cos beyond the mean +.33, p .040, error 10.4 vs 12.9 px; touch p .157, joints .672, image .273. Human (18 pairs, 12 demos): joints p .007 but error 18.4 vs 17.6 px; offset p .032, error 18.2. Pooled 39: all p >= .246. p < .01 AND a smaller error was required.
The image plane explains almost nothing of the joint change between two closes: hidden share median .93 (robot firm), .86 (human).
Moving further goes with success on the right hand (AUC .72 [.57, .85], 13 firm / 78 empty) but not on the left (.45 [.27, .65]). Exploratory, confounded with waiting time.
Offset beyond the firm 95 % limit (~12 px): natural first misses 8/99 (firm 13/249), later misses 35/101, staged first misses 14/23.
## E Frozen features + head (crop, shifted training incl. near contact)
(1) PASS: slope at leads <= 5 vertical .90, lateral .84 (without shifted training .13 / .28).
(2) PARTLY: robot right first .60 [.52, .68] vertical, .43 lateral; reopened left .85, right .52; left first .03 vertical, .10 lateral.
(3) FAIL: human regrasps nearer than staying +0.4 px [-3.2, 3.5], than joints only +0.4 [-2.5, 3.0]. Whole image without shifts +2.9 [1.2, 5.1], but the same head loses on the robot (-0.4 vs staying, -11.2 vs joints): 7 heads tried, not confirmed.
Offsets >= 12 px (out/compare.txt): lands >= 3 px nearer: ④ right 11/24, left 3/34; crop head right 19/24, left 15/34.
'joints' reaches slope .8 on the right by reading the shifted left arm: the synthetic slope alone can be passed by a shortcut that is worth 0 on robot images. Always test on robot frames.
**Verdict: criteria not all met. Corrective augmentation should fix visible, large offsets; nothing here shows that it fixes a natural first miss.**

# Designs
| design | data needed | constraints | evidence / cheap test | expected failure |
|---|---|---|---|---|
| (a) shifted scenes also at leads 0-9 and for an open hand waiting near the sock, wider lateral range, target = shifted closing position | existing demos | ok: general to garments, masks in training only | E: works for large offsets, best on the right; left first approach not shown | natural misses without a visible offset; new plan must not close before arriving (needs a hold or longer time to the close) |
| (b) hand pose changed with a corrective target, or weaker arm input | existing demos | ok | A: hiding the arm state changes the slope by only -.08 / +.06, so weaker arm input alone is REJECTED. Moving the hand needs rendered hands; (a) gives the same relative offset with fewer artefacts | hand and image disagree |
| (c) condition on the closing pose reached, train on demos + failed runs, choose the goal later | existing demos + 212 runs | ok, fits the later RL selection best | not tested. D: no signal for choosing the goal; goals after a miss are rare in demos | becomes trial and error at other places; needs robot runs to learn from |
| (d) real recovery demos | about 20-30 per hand (estimate; 6 did not generalise), offsets in all directions incl. depth | against the owner's wish for no added demos per motion | none without recording | direction still unseen if it is depth |
| (e) correction head on a crop around the hand | existing demos | ok, but a second controller beside ACT | E: same as (a), 2 of 3 parts | same as (a) |

# Recommendation
1. Do not start an ACT training as a fix for natural first misses. First settle what separates them from successes.
2. Keep (a), with the crop around the hand as extra image input, as the training candidate for visible offsets (up to about a third of the LATER misses, 8 % of the first).
Depth recording: head camera left + right together (see3cam_left is in the robot's camera configuration; not checked whether it runs) or one depth camera from the side, plus all joints incl. torso and head (now only links 10-27 are logged) or the hand pose, plus one calibration.
 Step 1: per hand 5 positions along the viewing direction (0, +-1, +-2 cm) x 4 closes = 20 closes. Step 2: at least 10 natural misses and 10 successes at the same placements.
 Depth is the cause if the depth error separates misses from successes with AUC >= .8 and an interval above .5, while the image offset stays near .5. Then stereo / depth input is the design to make; otherwise look at finger closing and cloth shape.
Criteria for training (a), fixed now. Before: the crop probe repeated with the final augmentation must reach >= .5 on robot frames for both hands, vertical and lateral (now failed by the left first approach). After, against ④, all needed:
 - robot frames with offsets >= 12 px: plan >= 3 px nearer in >= 60 % of the runs of each hand (④ 11/24 right, 3/34 left);
 - unseen demos: slope >= .7 vertical and >= .5 lateral at leads <= 10; closing position error not more than .5 px worse than ④, arm error not more than 5 % worse;
 - firm grasps wrongly opened not more than ④; empty closes still opened within 20 steps in >= 46/50;
 - best of the 50 cached plans >= 3 px nearer after a first miss clearly above chance (interval of the difference above 0; now 10/47 against 11.2).
Limits: 2-D hand position from a linear fit; opening by a colour rule; robot frames mostly visited by other models; miss labels from touch; about 5 % of firm grasps also exceed the offset limit.
