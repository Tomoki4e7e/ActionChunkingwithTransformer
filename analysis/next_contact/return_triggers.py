"""Where would RETURN's miss detector fire in the recorded demonstrations? (no policy, evaluation only)
Detector: ⑤'s touch surprise (residual-tactile encoder, log/sock_v4/off_nogeom_noattn_surprise_progress_drop03_tacdrop03) of a hand above
4.3968 for 6 consecutive steps (0.6 s); one trigger per crossing run. Train demos out-of-fold (as the threshold), test/eval demos with the
full encoder. Each trigger is labelled by the state of that hand at the trigger (progress_encoder/segment.py holds: firm hold = closed
and touch confirmed): 'after an empty close' (true miss: the hand closed in the last 3 s and is not holding), 'holding, one hand',
'holding, both hands (dressing)', 'open, reaching'.   -> out/return_triggers.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'analysis/progress_encoder')]
from progress_tokens import load_encoder, WORK
from segment import holds
M5 = ROOT / 'log/sock_v4/off_nogeom_noattn_surprise_progress_drop03_tacdrop03/20261222_0602_56/residual_tactile'
TH, RUN = 4.396837, 6

if __name__ == '__main__':
    torch.set_num_threads(3)
    info = torch.load(M5 / 'nets.pt', weights_only=False); enc = load_encoder(M5); feat = WORK / info.get('feat', 'feat'); fold_of = {k: f for k, f in info['folds'].items()}
    rows, steps = [], {}
    for f in sorted(feat.glob('demo_*.npz')):
        src, name = f.stem.split('__', 1); z = dict(np.load(f)); key = f.stem
        s = enc(z, fold_of[key])[1] if key in fold_of else enc(z)[1]      # 6 train demos are not in the encoder's folds (not fitted on)
        h = holds(dict(joint=z['joint'], touch=z['touch'].astype(np.float32), t=np.arange(len(z['joint'])))); T = len(s)
        both = h.all(1); steps[src] = steps.get(src, 0) + T; steps[src + ' dressing'] = steps.get(src + ' dressing', 0) + int(both.sum())
        for hand, w in ((0, 7), (1, 16)):
            run = 0
            for t in range(T):
                run = run + 1 if s[t, hand] > TH else 0
                if run == RUN:
                    closed = z['joint'][:, w] < .025; recent = closed[max(0, t - 30):t + 1].any()
                    state = 'holding, both hands (dressing)' if both[t] else 'holding, one hand' if h[t, hand] else 'after an empty close' if recent and not h[t, hand] else 'open, reaching'
                    rows.append(dict(split=src, ep=name, hand='LR'[hand], t=t, state=state))
    d = pd.DataFrame(rows, columns=['split', 'ep', 'hand', 't', 'state']); (HERE / 'out').mkdir(exist_ok=True); d.to_csv(HERE / 'out/return_triggers.csv', index=False)
    print('steps', steps)
    print(d.groupby(['split', 'state']).agg(triggers=('t', 'size'), episodes=('ep', 'nunique')).to_string())
    print('per 10 min of dressing (both hands holding):', {sp: round(len(d[(d.split == sp) & (d.state.str.contains('dressing'))]) / max(steps[sp + ' dressing'], 1) * 6000, 2) for sp in ('demo_train', 'demo_test', 'demo_eval')})
