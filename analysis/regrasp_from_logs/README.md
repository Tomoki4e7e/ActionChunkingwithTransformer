# Learning from the robot's own successful regrasps (option A)
Started 2026-12-24 21:05 JST. The coordinator's working decision, not yet the owner's.

## 1 Data gate, written BEFORE the segments were listed or counted
Known beforehand: about 11 right regrasps on 12-24 and about 10 earlier; adding 6 regrasp demos (⑨⑩) gave no held-out gain.
Unit = trial (one run on the robot). A segment is usable if a gripper closed empty before, was opened, closed again on cloth (not skin), and held >= 2 s.
- G1 amount: >= 15 training trials with a usable RIGHT regrasp left after holding out >= 5 whole trials (both 12-24 and earlier runs in both parts).
- G2 spread: >= 3 sock positions in training, none with more than half of the trials.
- G3 content: in >= 60 % of the right segments the hand closes at most 5 mm further up the leg than at the preceding first miss. Otherwise the data teach the drift that we want to remove.
- G4 new information: the segments were mostly produced by ④ itself. Measured with ④'s own newest plan on the segment's observations between the opening and the re-close:
  the recorded re-close position must differ from the plan's by a mean, along the leg, that is towards the foot-side (back) with a 95 % trial-bootstrap interval excluding 0.
  If not, the targets repeat what ④ already plans and one training cannot tell us anything about re-aiming.
Train only if G1-G4 all hold.

## 2 Result (2026-12-24): gate NOT passed, no training started
Files: listing.py -> out/candidates.csv, out/sheets (334 runs with pictures; 45 re-closes held >= 2 s after an empty close); gate.py -> out/gate.txt, out/segments.csv; lag.py, split.py = exploratory follow-ups.
Excluded after looking at the sheets: skin grasps (12.5cm_10), cloth not moving (10cm_07, 5cm_07), 39-step slip (first hold of 10cm_08), weak touch / hand leaves without cloth (ss16knobin 5cm_01, tac12k 5cm_01, camgeom 7.5cm_01), sock pulled off (camgeom 5cm_04).
| gate | result |
|---|---|
| G1 | 19 trials (11 on 12-24, owner-labelled; 8 earlier, picture-judged, 1 of them staged), 14 after holding out 5: fails by one |
| G2 | 10 and 12.5 cm give 14 of 19; 5 and 7.5 cm one each: met on paper |
| G3 | 8/19 at most 5 mm further than the first miss (.42 < .60): FAILS. 12-24: 8/11; earlier: 0/8 |
| G4 | the recorded re-close is 9.2 mm [5.8, 12.8] further UP the leg than ④'s own newest plan (12-24 only: 6.2 mm; further back in 1 of 11): FAILS, wrong sign |
G4 depends on the plans used: with the last 5 plans at the time of the close, held re-closes are ~0 from the plan (-2.1 [-7.0, +2.0], split.txt). In no version are they clearly further back.
Left regrasps: 8 trials (12-24: 12.5cm_01, 04, 07; earlier: 10cm_03, 10cm_04, 15cm_01 of m13r2, ss16k base 15cm_09, staged missL_10cm_02).

## 3 Conversions that would be needed (applies to any robot log used as a demonstration)
- Target = the next MEASURED state, as in the demos (not the command). Widths have the same range (0-.050 m).
- Time: robot .102 s, demos .134 s per step: resample states by interpolation, pictures by nearest frame.
- Torque/touch: the log holds causal Savitzky-Golay values, the demos centred ones (30,2 / 15,2): recompute from raw_state.csv (17 of 19 runs have it).
- Pictures: already 320x240 RGB. Sock/foot/robot/gripper masks are missing: SAM 2 as in src/prepare_online_eval.py.
- Learn only from the opening after the last empty close to the hold + pull-up; earlier failed closes never as targets (a chunk that starts in the segment cannot reach back).
- Hand-overs of a gap > .5 s (controller resets) inside a segment: none found in these 19 (max .23 s between pictures).

## 4 Criteria for a model trained on added regrasp data (fixed before any training; to be used for option B)
Held-out misses, never trained on: the 10 runs of 12-24 without a regrasp + the earlier failed runs; held-out regrasp trials/demos: one per position. Compared with ④, paired, run-level bootstrap.
1. planned re-close further back than ④'s by >= 5 mm, interval excludes 0; 2. share of planned re-closes at most 10 mm beyond the success pose: >= ④ + 20 points;
3. opens after empty closes >= 44/45 and >= 23/25; 4. wrong openings of a firm grasp <= 3/45; 5. unshifted closing error at most .5 px worse than ④ (upper interval end <= 1.5 px); 6. reach and stalls not worse than ④.
Touch before closing can only be measured on the robot (rollouts have no contact): share of re-closes with touch norm >= 1000 before the fingers move, reported from the first robot trials.
