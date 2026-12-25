"""④ (plain ACT) with one change: --scene_shift uses scene_shift_near.NearSceneShift (shifts also right before a grasp).
Same arguments as imitate_episodes.py. Writes near_shift.json beside the checkpoints; saves epoch 16000, last and best only."""
import json, os, sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def patch(args):
    import imitate_episodes
    from scene_shift_near import NearSceneShift
    from tactile_augment import parse_tactile_aug
    from tactile_empty_pattern import EmptyPattern
    if args.get('tactile_aug'):
        t = parse_tactile_aug(args['tactile_aug'])
        if tuple(t.gain) != (1., 1.) or t.taxel_sd != 0 or args.get('tactile_aug_right'):
            raise ValueError('near shift: the touch replacement is exact only for an offset-only --tactile_aug')

    def make(config, dataset_dir=None):
        shift = NearSceneShift(config, dataset_dir)
        if args.get('tactile_empty_pattern'):
            shift.preprocess = EmptyPattern(args['tactile_empty_pattern']).apply
        make.last = shift
        return shift

    imitate_episodes.SceneShift = make
    return imitate_episodes, make


if __name__ == '__main__':
    sys.path[:0] = [str(ROOT / 'src')]
    import torch, imitate_episodes
    from goal_act import keep_few_checkpoints
    args = vars(imitate_episodes.training_parser().parse_args())
    if not args.get('scene_shift'):
        raise SystemExit('--scene_shift is needed')
    module, make = patch(args)
    plain = module.make_policy

    def make_policy(cls, config):
        if config.get('ckpt_dir'):
            Path(config['ckpt_dir'], 'near_shift.json').write_text(json.dumps(asdict(make.last.config), default=float))
        return plain(cls, config)

    module.make_policy = make_policy
    torch.save = keep_few_checkpoints(int(os.environ.get('KEEP_EPOCH', 16000)))
    module.main(args)
