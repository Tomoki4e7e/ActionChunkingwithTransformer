"""Continue a stopped two_path run from its policy_rolling.pt (weights + optimizer) in a new checkpoint folder.
  RESUME=<.../policy_rolling.pt> TOTAL_EPOCHS=16001 python src/two_path_resume.py <the arguments of the stopped run>
Restored: weights, AdamW moments, epoch count (the learning rate is constant). Not restored: random states (samples, dropout, torque
hiding), so the run is seeded anew with seed + epoch and is not the run that would have continued. --num_epochs is set from
TOTAL_EPOCHS. policy_last.ckpt of the finished run is the end of epoch TOTAL_EPOCHS - 1 and is also written under that name.
For wandb: WANDB_RUN_ID=<id> WANDB_RESUME=must continues the same run."""
import os, re, sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import arm_touch_act as AF  # noqa: E402
import two_path_act as W  # noqa: E402

if __name__ == '__main__':
    source, total = Path(os.environ['RESUME']), int(os.environ.get('TOTAL_EPOCHS', 16001))
    state = torch.load(source, map_location='cpu', weights_only=True)
    first = state['epoch'] + 1
    policy = {}

    def make(config):
        policy['it'] = p = W.make_two_path_policy(config)
        p.load_state_dict(state['model'])
        return p
    AF.make_arm_touch_policy = make
    module = AF.patch_training()
    write = torch.save      # keep_few_checkpoints of AF.patch_training

    def save(obj, path, *a, **k):
        mark = re.search(r'policy_epoch_(\d+)_seed', str(path))
        if mark and int(mark.group(1)) % 1000 == first % 1000 and 'last' not in policy:
            target = Path(path).with_name('policy_rolling.pt')
            write(dict(epoch=int(mark.group(1)), model=obj, optimizer=policy['it'].optimizer.state_dict()), target.with_suffix('.tmp'))
            os.replace(target.with_suffix('.tmp'), target)
        if 'policy_last' in str(path):
            policy['last'] = True
            write(obj, Path(path).with_name(f'policy_epoch_{total - 1}_seed_0.ckpt'))
        return write(obj, path, *a, **k)
    torch.save = save
    plain_optimizer, plain_train = module.make_optimizer, module.train_bc

    def make_optimizer(cls, p):
        optimizer = plain_optimizer(cls, p)
        optimizer.load_state_dict(state['optimizer'])       # after policy.to(device)
        AF._jitter.pop('rng', None)
        module.set_seed(first)
        print(f'resumed from {source}: next epoch {first} of {total}, lr {[g["lr"] for g in optimizer.param_groups]}')
        return optimizer

    def train_bc(train, val, config, run=None):
        return plain_train(train, val, dict(config, epoch_offset=first), run)
    module.make_optimizer, module.train_bc = make_optimizer, train_bc
    module.main(dict(vars(module.training_parser().parse_args()), num_epochs=total - first))
