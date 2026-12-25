# v2: visible-offset re-aiming (candidate (a) of ../README.md)
Definitions and criteria written 2026-12-24 ~15:40 JST before the scripts here were run (seen before: ../README results and a table by sock position, see "seen"). No robot. Model ④, seed 0.

## Stage 1: why does the left hand look as if it does not follow on robot frames (.03) but does on shifted demos (.90)?
Seen: in ../out/probe_robot.csv the left measured offset depends on the sock position (y +8.4 px at 5 cm to -2.6 at 15 cm). The ruler assumes that a firm grasp has the SAME hand-to-opening offset everywhere.
T1 ruler. Firm closes of train demos and robot runs: hand at the close = a * opening + c per hand and axis (a = 1 assumed by the old ruler). Offset sd by the old ruler, after fitting a (position-aware ruler, fitted on demos only), jitter of the opening between frames 1-10 steps apart in the same approach, residual of the joint -> pixel map against the gripper mask (demos).
   'Ceiling': the same regression (true remaining move ~ offset) for the demonstrators, leads <= 5 and 20-30. A model cannot be asked to follow more than the people did on this ruler.
T2 artefacts (unseen demos, leads <= 5, v1 crop head retrained as in ../probe.py). Two edits in a row, shifts a then b, net n = a + b: predicted move = alpha * n + beta * a. Cases: net 0 (b = -a), net n with extra artefacts, single edits. beta = reliance on the edit traces. Also single edits with the edge of the moved region feathered (3 px).
T3 domain: robot frames that have masks (dataset/online_eval, runs after the joint_6 fix), first approach, leads 1-10, edited in the same way: slope for left / right. Same images, same hands, known displacement.
T4 moved-sock runs (33 runs, sock moved by hand, no editing): change of the predicted closing position between frames before and after the move in the same run, against the change of the measured opening (both leads <= 40, hand open).
Verdict: MEASUREMENT if T3 left >= .7 both axes and (position-aware sd - jitter small: sd <= 3 px, or ceiling <= .3); ARTEFACT if |beta| >= .3 or net-0 edits move the prediction >= .3 of a; DATA / DOMAIN if T3 left < .5 while T2 is clean; INABILITY if shifted demos fail too.
T5 (added ~15:55 after T1-T4, before running it; T4: left lateral follow only .31 [.08,.50] on really moved socks although T3 gave .79-.88). In those runs the upper leg stays and the foot with the sock swings, by up to 20-30 px; the edits move leg and sock together by at most 12 px.
   Robot frames with masks, leads 1/5/10: rigid shifts against 'swing' shifts (0 at the top of the image, full from the opening down), lateral +-6 +-12 +-20, vertical +-12 +-24 (rigid only). Slope by sign and size.
   Swing slope <= .6 x rigid = the head uses the leg as the cue (DATA gap: the training edits always move both); slope falling beyond 12 px = range too small.

### Stage 1 result (out/stage1.txt, t4.txt, t5.txt)
The .03 is a MEASUREMENT problem; a second, real gap (lateral, swinging limb, more than 12 px) lies in the data.
- Ruler: left closing height = .61 x opening height [.59, .65] (demos .61), so the 'needed offset' of the old ruler (a = 1) is mostly the sock position. Allowing for it, the true left variation at the first approach is 2.0 px sd (vertical); slope .03 -> .26 [.14, .37] at leads <= 5 and .18 -> .72 [.61, .83] at leads 20-30.
- Ceiling: at leads <= 5 the demonstrators' own remaining move has slope 0 on this offset (.03 [-.04, .11]): the hand is there already. Low slopes at natural first approaches near the close cannot be read as 'does not follow'.
- Edited robot frames (52 runs, known displacement), leads 1/5: left .87/.91 vertical, .79/.85 lateral; right .97/.99, .91/.93. Not a domain problem.
- Artefacts: beta <= .03, net-0 edits move the prediction by <= .10 px per px. Not a shortcut on edit traces.
- Really moved socks (missL runs): left lateral only .31 [.08, .50]. There the upper leg stays and the foot swings. Swing edits: left .71/.59/.40 at +6/+12/+20 px (rigid .82/.77/.64). So part of the cue was the leg moving along, and the training range (12 px) was too small.

## Stage 2: near-closing shift (src/scene_shift_near.py; written before the gate was run)
One change to ④: `--scene_shift` uses NearSceneShift. Augmentation only, no crop input: ④ itself (whole image) already follows vertically, so first see whether the data alone suffice; one change, no latency cost. The crop comes later only if the ACT fails where the crop probe passes.
- Near closing: free hand fixed in image and state; scene and holding arm shifted. Speed limit = 90th percentile of the demonstrators' 10-step speed (left 1.4, right 2.0 px/step): 20 px need 15 / 10 steps. If the closing motion starts earlier, the whole future (both arms, grippers, torque, touch) is delayed. Until arrival the gripper stays open; the last 8 recorded steps keep their timing. Linear growth (see the docstring): an eased start would make a replanning policy stand still.
- Touch: in the demos the open hand touches the garment from about 8 steps before the close (20-60 x the no-contact level). After the shift this contact is false, so input and early targets come from a contact-free step of the same approach. Not shifted: closing motion already running.
- Hovering / reopened hand: treated the same, whatever the time to the next close.
- Range: ellipse +-20 px lateral (moved socks: up to 20-30), +-23.2 vertical (as before). Joint change for 20 px: 7.1 deg rms left, 4.0 right; nearest demonstrated approach pose 2.6-3.7 / 2.0-3.6 deg away, about the spacing of the demonstrated closing poses (2.9-4.6). Beyond the demonstrated joint range (+2 deg) in 9-16 % left, 1-3 % right; combined extremes would be 42 %, hence the ellipse.
- Half of the shifted samples swing (upper limb fixed at the image border). p = .5 as before, so half of the near-closing samples stay unshifted.

## Stage 3: gate, fixed before running (probe with the v2 data, otherwise as v1; same head, 3 seeds)
G1 unseen demos, leads <= 5, shifts up to 12 px: slope >= .8 per hand and axis, rigid and swing.
G2 robot frames, each hand and axis, interval above 0. Natural first approaches near the close cannot be used (ceiling 0). Substitutes: (a) edited robot frames, swing and rigid, up to 12 px: >= .7; (b) really moved socks: left lateral within-run slope (t4) >= .5 with an interval above 0; right vertical, position-aware staged slope at leads <= 5 >= .5 with an interval above 0; (c) position-aware natural slope at leads 20-30 above 0 for each hand and axis.
G3 unshifted closing position, unseen demos, leads <= 5: median error not more than .5 px worse than the head trained without shifts (paired).
All needed; otherwise no ACT. Reported, no criterion: 20 px, reopened hand, regrasps.

### Gate result (out/gate.txt): NOT PASSED -> no ACT training
G1 met, G2 met, G3 failed: unshifted closing error at leads <= 5 is .92 px (left) and .75 px (right) worse than without shifts (limit .5).
Diagnosis (gate_ratio.py, written after the failure, before running it; it does not turn the gate into a pass): the probe was trained on 3 shifted : 1 unshifted samples, whereas the planned ACT training has 1 : 1 (p = .5). Variants: 1 : 1; 1 : 1 with twice the steps; each with seeds 0-2 and 3-5; noise floor = no-shift heads of seeds 3-5 against seeds 0-2.
Diagnosis result (out/gate_ratio.txt; slopes of G1): the ratio is not the cause. Loss (median) at 3:1 .93/.75 (left/right), 1:1 .52/.81, 1:1 with twice the steps .44/.44; seeds 3-5: .78/1.32, .87/.81, .52/.47. Noise floor -.08 to +.03. At 1:1 the right rigid lateral slope is .76-.79, below the .8 of G1; in the gate itself it was right at the limit (.80 rounded).
Reading: a real trade. Without shifts 'the hand is already near its goal' is the best predictor right before closing; a head that follows the garment gives part of that up. The loss (.4-1.3 px) is small against the spread of firm robot grasps (left 2-3, right 2-4 px after the position-aware fit), but whether it costs grasps is not known from this probe. The fixed gate stands: no ACT was trained; stage 4 not run.
Limits: image-only head on frozen features (ACT also has joints, touch, its own fine-tuned backbone); right vertical moved-sock evidence rests on 10 runs, its within-run interval spans 0 (-1.04 to .75), the criterion used the position-aware staged slope.

## Stage 3b: exploratory ACT training ⑮ although the gate FAILED (written 2026-12-24 ~15:40 JST, before training)
The gate failed and stays as it was: unshifted closing error .92 / .75 px worse, limit .5. One ACT is trained nevertheless, as an exploratory test, because the image-only probe cannot tell what the loss is in an ACT that also has joints and touch. This was decided by the project's coordinator session, not by the owner (question to the owner open). Stop if the owner objects. (Changed 15:50 on the owner's request: it keeps running when a robot trial starts.)
⑮ = ④ (same 100 demos, settings, seed 0, 16000 epochs); only change: NearSceneShift (src/near_shift_act.py, train_sock_v4_near_shift.sh, log/sock_v4/off_nogeom_noattn_nearshift). No crop input.
Fixed before training: the substituted contact-free touch was taken from raw states and missed ④'s empty-pattern removal and offset augmentation; now applied as a change to the augmented input. out/check_dataset.txt: statistics equal to ④, unshifted samples bit-identical to ④'s pipeline with all augmentations on.

### Acceptance criteria for ⑮ against ④ (fixed before training; one seed each)
Closing position = planned hand position at the plan's OWN first closing step (width < 25 mm, last step if none), since ⑮ may delay the close. Unseen demos = test + eval.
- A1 unshifted accuracy: closing position error, leads 1/5/10, paired by demo, per hand: median difference <= +.5 px AND upper end of its 95 % interval <= +1.0 px; arm error on unseen demos <= 5 % worse.
- A2 following (rigid and swing, shifts <= 12 px lateral, <= 16 vertical), leads <= 10, both hands: >= .7 vertical, >= .5 lateral on unseen demos; >= .5 both on edited robot frames; difference to ④ above 0 with its interval. Leads 45/30/20: not more than .1 below ④. Open hand after a miss: reported (few cases).
- A3 really moved socks: left lateral within-run slope >= .3, interval above 0 and higher than ④; right vertical higher than ④.
- A4 normal closing: self-close rollouts with the controller's rule closed >= 43/45, median own close at most 3 steps later than ④; unseen demos unshifted, leads <= 10: planned close at most 1 step later (median), share of plans without a close at most 2 points above ④.
- A5 touch: opens after misses >= 43/45 synthetic and >= 23/25 real; wrong openings <= 3 in the rollouts and <= 15 while held in demos (④ 45, 25, 1-3, 13).
- A6 right-arm reach on real inputs not more than .05 below ④ at 12.5 and 15 cm.
- A7 stall simulation: not more stalled runs than ④.
- D1 (for the later selector, not for adoption): best of 50 cached plans >= 3 px nearer after a first miss, difference to chance with an interval above 0 (④ 10/47 against 11.2).
Adopt (= propose for a robot test) only if A1-A7 all hold. If only A1 fails: report the trade, do not adopt.

### Stage 4 result: ⑮ against ④ (2026-12-24 20:50 JST; one seed each) -> NOT adopted (A1, A2, A3, A5 fail)
out/act_compare.txt, out/m15_eval.txt, d1/m15/out/d1.txt. Steps before 20:26 ran on the CPU (cpu_eval.py, same numbers as on the GPU within .015 px), the rest on the GPU after the robot trials. Step T skipped (used by no criterion).
- A1 FAIL: closing error, leads <= 10, median difference L +.31 [-.43, 1.15], R +.86 [-2.27, 2.38] px. Arm error equal (4.98 / 4.98 deg).
- A2 FAIL only for the left vertical on demos (.64, limit .7; ④ .52). Lateral .63 / .79 (④ .11 / .12), edited robot frames .68-1.14. Leads 20-45 not lower by more than .05.
- A3 FAIL: really moved socks L lateral .37 [.01, .62] (④ -.07) met; R vertical .00 [-.20, 1.37] (④ .10) not higher, n 10.
- A4 met: 45/45 own closes, -2 against -1 steps; planned close at most 1 step later.
- A5 FAIL by one: opens 45 and 44 of 45, real 24/25; wrong openings 2 (hold) and 4 (vary), limit 3 (④ 1 and 3); demos 10 (④ 13).
- A6 met: reach 12.5 cm +.02 [-.07, .14], 15 cm -.048 [-.09, -.01] (limit -.05).
- A7 met: stalled rollouts (not reached and > 40 still steps, average rule) 14 of 30, ④ 18.
- D1: first misses 12/42 against 11.4 by chance (④ 10/47, 11.2); later 9/20 against 6.1.
