"""The real program object (ACT + JEPA on the GPU, no ROS, no robot) on the pictures and states of one recorded run, against the replay; and its time per step."""
from replay import *
import rt_control_ACT_rereach as program
run, n = 'eval_m4r2bin_m4r2_trial_12.5cm_02', 330
a = program.parse_args(['--ckpt_path', str(CKPT), '--temporal-agg', '--binary-gripper', '--gripper-agg-weight', '1', '--rereach-arm', 'jepa', '--steps', str(n)])
program.RereachPolicy.options = a; p = program.RereachPolicy(CKPT, 'cuda:0', 1, True, .01, 1); p.gripper_agg_weight = 1.; print('warm-up s', [round(x, 3) for x in p.warmup()])
d = table(run)[:n]; S = d[COLS].to_numpy(); out, ms, on = [], [], []
for t in range(n):
    im = picture(run, d.step[t]); b = time.perf_counter(); out.append(p.step(im, S[t], t)[1][:18]); ms.append(1000 * (time.perf_counter() - b)); on.append(p.rereach.hands['right'].active)
g = pd.read_csv(ME / f'out/replay/{run}.csv.gz'); g = g[(g.side == 'right') & (g.t < n)]; e = np.rad2deg(np.abs(np.array(out)[g.t][:, 9:16] - g[[f'C_j{j}' for j in range(1, 8)]].to_numpy()))
on, ms = np.array(on), np.array(ms); print(f'C against the replay: {len(g)} steps, largest difference {e.max():.4f} deg; steps in a re-reach {on.sum()}')
print('ms per step, median / max: normal %.1f / %.1f, re-reach %.1f / %.1f' % (np.median(ms[~on]), ms[~on].max(), np.median(ms[on]), ms[on].max()))
