# Next-contact goal check (offline, no policy training)

Question: right after a missed grasp, does a goal predictor trained only on the 100 training demos point to where the hand
actually grasped next, or back to where it missed?

Written BEFORE running (2026-12-22). Criteria, pooled over the regrasp demos (frames from the reopening after a non-grasp close
until the next close), episode-level bootstrap 95 % intervals:
- usable: predicted goal pose closer to the pose grasped next than to the missed pose
  (mean of d(goal, missed) - d(goal, next) > 0 with the interval above 0), direction cosine between the predicted and the real
  correction with the interval above 0, and the image+pose predictor better than the pose-only predictor on that cosine
  (difference interval above 0).
- not usable: the test is decidable and the conditions above fail (intervals include or lie below 0).
- undecidable: the real corrections (median of d(missed, next)) are smaller than the predictor's error on ordinary held-out reaches
  in the last 2 s before contact, or fewer than 8 regrasp episodes have usable frames.
Secondary (25 real-robot misses): the predicted move reduces the gripper-to-opening offset (cosine > 0) in more than 60 % of the
closes. The offset is OFF16K's estimate, used for scoring only.
Distances: joint space (RMS over the 7 joints, deg) and gripper position in the image through the linear fit
scene_shift_fit.npz (no forward kinematics model in the repository).

Change made 2026-12-22, before any result was seen (nothing had been run yet): mean/max pooling drops where things are in the image,
so a second image representation that keeps position was added: spatial softmax over ④'s projected feature map (expected x, y per
channel, 512 x 2 = 1024 values) at temperatures 1 and 5. The image representation (pooled, spatial softmax T=1 or T=5, or pooled +
spatial softmax) and the regularization are chosen by 5-fold episode-wise cross-validation inside the 100 training demos only
(seed 0); the main verdict uses the selected one, the others are reported as secondary (seed 0). Axis order is checked with
mirrored images (`probe.py sanity`). Criteria, baselines, seeds and excluded inputs are unchanged.

## Exploratory follow-up (written 2026-12-23 before running; NOT confirmatory)
The main check above gave "not usable" with ④'s frozen features. To tell whether the failure lies in ④'s features or in the
correspondence itself, the identical probe (same labels, splits, inputs, baselines, criteria, CV choice of readout inside the 100
training demos) is repeated with only the image features changed:
- `PROBE_FEATS=off`: OFF16K's projected feature map (diagnostic only: OFF16K was trained with the garment-geometry auxiliary loss,
  so its features are garment-specific; this only says whether position-aware features help);
- `PROBE_FEATS=dinov2`: frozen DINOv2 ViT-S/14 (official facebook/dinov2-small weights), patch tokens on a 17 x 23 grid, the same
  pooled / spatial-softmax readouts.
The 12 regrasp demos and the 26 real misses have already been looked at once (main check), so any positive result here is
exploratory and needs fresh data to be confirmed. Added descriptive breakdowns: ordinary unseen reaches vs after a miss, demo vs robot
images, left vs right, by distance to the goal; how close the pose-only predictor stays to the training-mean grasp pose; a visual check
of whether the hand hides the target after a miss.
