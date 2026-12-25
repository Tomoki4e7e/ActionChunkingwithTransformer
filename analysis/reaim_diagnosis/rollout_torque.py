"""The closed-loop rollout of analysis/progress_act/evaluate.py with one change: after the close the torque is the RECORDED torque of the
same run (step c + k), not frozen at the mean of the 10 steps before the close. Image frozen at the close and perfect tracking as before.
  python rollout_torque.py <off | checkpoint> <name>   -> analysis/progress_act/out/<name>_rectorque_rollout.csv
Note: in the synthetic 'miss' scenes (a firm-grasp run whose touch is replaced by an empty close) the recorded torque is the one of the
grasp, so a miss and its control differ only in the touch."""
import inspect, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'progress_act'))
import evaluate as E
old = "for r in rolls: r['x'][R.TAC[r['d']['side']]] = R.tactile("
src = inspect.getsource(E.rollout)
assert src.count(old) == 1
src = src.replace(old, "for r in rolls: r['x'][18:36] = r['d']['S'][min(r['d']['c'] + k, len(r['d']['S']) - 1), 18:36]; r['x'][R.TAC[r['d']['side']]] = R.tactile(")
exec(compile(src, E.__file__, 'exec'), E.__dict__)
if __name__ == '__main__':
    import torch; torch.set_num_threads(3)
    tag, name = sys.argv[1:3]
    E.rollout(E.Policy(E.CKPT if tag == 'off' else Path(tag).resolve()), name + '_rectorque')
