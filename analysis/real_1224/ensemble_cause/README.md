# Which plans of the ensemble move the right hand up the leg after a miss? (2026-12-24; read-only, 50 runs of ④, owner labels)
x = up the leg, mm, from joints (differences only). 19 of the 21 runs with a first right miss re-closed (8 failed, 11 regrasped); 2 failed runs never closed again.
replay.py: plans recomputed from the recorded inputs, weights with the robot's code logic (k .01, gripper weight 1, fade 10, resets): logged command reproduced within .002 deg.
decompose.py, motion.py: exact split by plan age and by when the plan was made; counter.py: other weights; probe.py: inputs swapped one by one; earlier.py: 19 earlier runs; extra.txt, example_10cm_04.png (plot.py).
Findings
1. The hand goes up while the gripper is closed on nothing and comes partly back while it is open (all 45 earlier cycles too). Failed runs, first cycle: +20.0 up, -0.8 back; regrasped +8.3 / -10.0.
2. The rise while closed comes from plans made BEFORE the close (they expect a grasp, then pull up), mainly 20-49 steps old. Plans made while closed aim ~18-24 mm back from the hand.
3. After the opening the old plans are nearly gone (weight 0-.15 at the re-close), but the network's own newest plans aim higher: failed +17 mm, before the miss -15.
   Probe (not proof): picture 14 of 33 mm, left arm 6-10, torque 5, right-arm joints 1.5-2, touch ~0-4.
4. Leaving plans out changes the re-close by -3..+5 mm only. LIMIT: pictures (and all but the right joints) stay recorded, and the picture is the strongest cue, so this cannot show what an earlier correction would do.
So: old plans start the rise, the network's own output keeps it. Not separated: whether the picture acts through the visible hand, the moved garment or both. n = 8 failed runs.
