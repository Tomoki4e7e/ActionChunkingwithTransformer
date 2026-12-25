# Why do grasps miss, and what do people change when the next grasp works? (analysis only)

Written 2026-12-23 BEFORE running anything in this folder. No training, no robot, no change to existing code or data.

## Data
- Human regrasps: the 12 held-out regrasp demos (analysis/regrasp_folds/folds.json; test 11 + eval 1). A "miss" = a close of a hand
  whose touch 0.8-2.3 s after closing is not 'grasp' (reach_set_eval.contact_label, the tactile label used everywhere), followed by a
  later firm close of the same hand. Normal variation = spread of the first firm-grasp pose over the ordinary demos (all splits) at the
  same sock position (cm label), per hand.
- Robot: first closes of the real runs (analysis/empty_regrasp/closes.csv): misses (label empty) and successes (grasp). Runs named
  missL/missR/shallow* are STAGED (sock opening moved on purpose so the claws do not reach it, docs/real_robot_tacoffset.md);
  'normal' runs are natural. Staged and natural are reported separately; causes of staged misses are not generalized.

## Geometry
- Forward kinematics from the AIREC3 URDF on this PC (~/RL_tsukakoshi_ws/AIREC_description/urdf_output/airec3_gripper_v5.urdf; the
  v2 file differs in the joint_7 frame, both are tried). Torso and head joints are not recorded: positions are expressed in the upper
  torso frame (torso_link_3), which carries both arms and the head. 'Robot base axes' assume the torso joints at zero (stated).
- Validation: there is no recorded end-effector pose. The fingertip midpoint of each gripper is projected with a camera matrix
  (3 x 4, DLT) fitted to the gripper centroids in the image (segmentation masks) over training-demo frames; the URDF variant and the
  image-left/right assignment with the smallest held-out reprojection error are kept. FK is called trustworthy if the median held-out
  reprojection error is <= 8 px (gripper centroid noise is a few px) and the error does not grow with distance from the fit frames.
  Otherwise: joint space + image coordinates only, and depth cannot be separated.
- Depth axis = the camera viewing ray through the gripper (camera centre from the fitted matrix). Image-plane axes = camera x (right)
  and y (down) projected orthogonal to the ray. Gripper axes from the FK rotation of the gripper base.

## What would support which explanation (decided now)
Per component (depth, image-x, image-y; base x/y/z; gripper axes; wrist orientation; opening width; close speed), human correction
Delta = pose at the successful close - pose at the missed close, per episode (one value per episode; mean over a hand's misses):
- depth / insertion error: the depth component carries > 50 % of the squared correction on average, its episode mean has a 95 %
  bootstrap interval excluding 0, the same sign in >= 75 % of the episodes, and its size >= 1 SD of normal grasp-to-grasp variation
  along that axis. For robot misses: the depth offset of the closing pose against successes at the same placement has an interval
  excluding 0 (e.g. too shallow).
- biased initial reach: the same consistency conditions hold for an image-plane / lateral / vertical component instead (one-sided
  offset), e.g. right-hand misses too low in the image.
- random scatter: no component meets the consistency conditions, corrections are about the size of normal variation and their
  directions are spread (mean resultant length of unit corrections < 0.5).
- undecidable: FK/camera fails validation (then depth is undecidable by definition), fewer than 6 usable episodes per hand, or the
  intervals are too wide to tell a consistent offset (> 1 SD of normal variation) from none.
Small samples (12 human episodes, ~25 robot first misses, few natural ones) are stated with every number; nothing here is confirmatory.

## Which approach each outcome favors
- depth/insertion error -> a corrective motion along the approach direction (push deeper / re-approach), e.g. a contact-driven
  insertion primitive or depth-aware visual input; RETURN-and-replan alone would not change depth.
- biased initial reach -> fix the reach (calibration, data at that placement, image-to-target mapping), not regrasp behaviour.
- random scatter -> regrasp needs fresh perception after backing off (a new view), not a learned fixed correction.
- undecidable -> collect a calibrated camera / recorded end-effector pose first.
