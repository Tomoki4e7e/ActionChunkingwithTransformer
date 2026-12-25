# Can Temporal Action Selection (arXiv 2511.04421v2) be used here? Feasibility on recorded data (written 2026-12-23 20:35 JST before computing)
TAS: at every step choose ONE of the cached plans for "now" (age 0..k-1) with a small network, base policy frozen; the paper trains it by online RL (PPO).
No simulator exists here, so two questions are checked with ④'s recorded plans (CPU, no robot, base policy untouched):
A Ceiling: does the candidate set contain the right action? Ages 0-28 (every 2nd). misses (20 first closes of today): some candidate opens (> 35 mm) within 20 steps;
  at the recorded firm closes: some candidate says closed (< 25 mm). Needed: >= 90 % of misses and closes.
B Can the choice be learnt WITHOUT RL? Selector as in the paper (query = MLP(state, candidates), key = MLP(candidate), cosine / temperature), trained on the
  40 demos ④ has not seen, label = candidates closest to the recorded next action (all 18 arm + gripper values, scaled by the action std). Input: joints, torque, touch, candidates; no image.
  Test = today's real closes (open loop), 3 seeds: closes <= 5 steps after the recorded close in >= 90 % of 59 firm grasps; opens within 20 steps in >= 14/20 misses;
  opens on <= 2/59 firm grasps; arm lead along the actual motion not below the current ensemble's (else it stalls).
B fails if any seed majority (2 of 3) fails a test. Chosen before looking; the real closes were used in earlier analyses, so exploratory.

## First pass (20:30 JST, out/tas.txt) and plan of the second pass (written before running it)
A passes for misses (19/20) and firm closes (59/59 have a "closed" candidate). B: closes in time 59/59 in all seeds, opens within 20 steps on 5 / 11 / 9 of 20 misses (needed 14),
wrong opens 2 / 1 / 2 of 59, arm lead below the ensemble in all seeds -> fails, but better than any single weight. Validation loss was still falling at the last epoch in two seeds.
Second pass, one change decided from the validation loss only: up to 150 epochs, early stop (patience 20). The 10 demos of the lag simulation are held out completely.
Tests: today's closes again; the 115-scene self-closing rollout; lag simulation, also with a fixed age 5 / 10 / 20 / 40. Phase-2 bar (coordinator's brief): closes >= 43/45 with
|median delay| <= 3 steps, opens >= 38/45 synthetic and >= 20/25 real, wrong opens <= 2/45, lag simulation not below the current average (4/10, 4/10).

# Result (21:02 JST): the version without RL FAILS; TAS as published needs a simulator we cannot use yet -> not implemented, no branch made
- today's closes (out/tas2.txt): on time 59 / 58 / 59 of 59; opens within 20 steps 4 / 8 / 10 of 20 misses; wrong opens 1 / 5 / 1 of 59.
- 115 scenes, self-closing (out/selfclose.txt; bar in brackets): closed firm 36 / 27 / 34 of 45 [43], synthetic misses opened 16 / 17 / 20 of 45 [38], real misses opened 5 / 1 / 12 of 25 [20],
  firm wrong opens 1 / 1 / 1 [2], median close delay 8 / 11 / 7 steps [3], largest arm step 16-22 deg. The open-loop "on time" above does not survive when the hand has to close by its own command.
- lag simulation (2 of 3 seeds; out/run.log): approach and pull 0/10 (current average 4/10, 4/10); always age 5 / 10 / 20 / 40: approach 1 / 1 / 3 / 3, pull 1 / 2 / 3 / 3 with steps up to 13-26 deg.
- Label problem: "closest to the next demo action" favours the newest plan (33 % of steps) = small motion.
- All candidates come from ④, so TAS cannot supply a re-aim that ④ never plans.
- sock_dressing_simulation: its progress notes say dressing is not achieved and the grasp reaction to the robot is not implemented.
