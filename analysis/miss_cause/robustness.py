"""Do the gripper-frame components of the human corrections depend on the URDF variant (joint_7 frame of v5 vs v2)?"""
import sys; import numpy as np
sys.argv = sys.argv[:1]
import analyze as A, geometry as G
for v in ('v5', 'v2'):
    A.fk = G.FK(v); reg, first = A.demos(); r = reg[reg.in_regrasp_set]
    for side in ('L', 'R', None):
        g = r if side is None else r[r.side == side]; per = g.groupby(['ep', 'side'])[['grip_approach_mm', 'grip_lateral_mm', 'grip_normal_mm', 'base_x_mm', 'base_y_mm', 'base_z_mm']].mean()
        print(v, side or 'both', {c: '%+.1f [%+.1f, %+.1f] n=%d' % A.boot(per[c]) for c in per})
