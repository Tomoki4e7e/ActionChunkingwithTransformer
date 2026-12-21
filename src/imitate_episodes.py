import csv
import os
from pathlib import Path
import shutil
import yaml
import numpy as np
import pickle
import argparse
import matplotlib.pyplot as plt
import torch
from contextlib import nullcontext
from copy import deepcopy
from tqdm import tqdm
from einops import rearrange
import datetime
from dataclasses import asdict, replace
from utils import EpisodicDataset, load_data
from rgb_augment import RGBAugmentConfig, parse_geometry
from mask_augment import MaskAugmentConfig, OcclusionAugmentConfig
from tactile_augment import parse_tactile_aug
from scene_shift import SceneShift, parse_scene_shift
from residual_tactile import ResidualTactileFeatures
from tactile_empty_pattern import FILE as EMPTY_PATTERN_FILE, EmptyPattern, checkpoint_pattern
from utils import compute_dict_mean, set_seed, detach_dict # helper functions
from policy import ACTPolicy, CNNMLPPolicy
from image_input import ACTIVE_CHANNELS, UNION_DEPTH_RGB, training_image_config
from visualize_episodes import save_videos

# from sim_env import BOX_POSE

import IPython
e = IPython.embed

def main(args):
    set_seed(1)
    # command line parameters
    is_eval = False
    ckpt_dir = os.path.join(args['ckpt_dir'], datetime.datetime.today().strftime('%Y%m%d_%H%M_%S'))
    policy_class = args['policy_class']
    onscreen_render = args['onscreen_render']
    task_name = args['task_name']
    batch_size_train = args['batch_size']
    batch_size_val = args['batch_size']
    num_epochs = args['num_epochs']

    if args['device'] >= 0:
        device = 'cuda:{}'.format(args['device'])
    else:
        device = 'cpu'

    if not os.path.isdir(ckpt_dir):
        os.makedirs(ckpt_dir)
    
    # get task parameters
    is_sim = False
    '''
    is_sim = task_name[:4] == 'sim_'
    if is_sim:
        from constants import SIM_TASK_CONFIGS
        task_config = SIM_TASK_CONFIGS[task_name]
    else:
        from aloha_scripts.constants import TASK_CONFIGS
        task_config = TASK_CONFIGS[task_name]
    dataset_dir = task_config['dataset_dir']
    num_episodes = task_config['num_episodes']
    episode_len = task_config['episode_len']
    camera_names = task_config['camera_names']
    '''
   
    dataset_dir = args['dataset_dir']
    episode_len = args['episode_len']
    camera_names = ['camera_right'] # TODO
    # camera_names = ['cam1']
    
    # fixed parameters
    state_dim = args['state_dim']
    separate_tactile_token = args.get('separate_tactile_token', False)
    if separate_tactile_token and policy_class != 'ACT':
        raise ValueError('--separate_tactile_token is an ACT option')
    image_mode = args.get('image_mode')
    if image_mode is not None and policy_class != 'ACT':
        raise ValueError('--image_mode is an ACT option')
    start_metric_splits = args.get('start_metric_splits') or []
    if start_metric_splits and (state_dim != 216 or policy_class != 'ACT'):
        raise ValueError('Start metrics require the 216-channel sock ACT joint layout')
    lr_backbone = 1e-5
    backbone = 'resnet18'
    if policy_class == 'ACT':
        enc_layers = 4
        dec_layers = 7
        nheads = 8
        policy_config = {'lr': args['lr'],
                         'num_queries': args['chunk_size'],
                         'kl_weight': args['kl_weight'],
                         'hidden_dim': args['hidden_dim'],
                         'dim_feedforward': args['dim_feedforward'],
                         'lr_backbone': lr_backbone,
                         'backbone': backbone,
                         'enc_layers': enc_layers,
                         'dec_layers': dec_layers,
                         'nheads': nheads,
                         'camera_names': camera_names,
                         'separate_tactile_token': separate_tactile_token,
                         'attn_guide_weight': args.get('attn_guide_weight') or 0.0,
                         'attn_guide_goal': args.get('attn_guide_goal') or 0.5,
                         'attn_guide_min_cover': args.get('attn_guide_min_cover') or 0.1,
                         'proprio_dropout': args.get('proprio_dropout') or 0.0,
                         'tactile_dropout': args.get('tactile_dropout') or 0.0,
                         'geom_aux_weight': args.get('geom_aux_weight') or 0.0,
                         'geom_aux_source': args.get('geom_aux_source') or 'backbone',
                         }
    elif policy_class == 'CNNMLP':
        policy_config = {'lr': args['lr'], 'lr_backbone': lr_backbone, 'backbone' : backbone, 'num_queries': 1,
                         'camera_names': camera_names,}
    else:
        raise NotImplementedError

    if args.get('plan_prefix_len'):
        if policy_class != 'ACT' or not 0 < args['plan_prefix_len'] <= args['chunk_size']:
            raise ValueError('--plan_prefix_len is an ACT option, between 1 and --chunk_size')
        policy_config['plan_prefix_len'] = args['plan_prefix_len']
        policy_config['plan_prefix_drop'] = args['plan_prefix_drop']

    residual_features = None
    if args.get('residual_tactile'):
        if policy_class != 'ACT' or state_dim != 216:
            raise ValueError('--residual_tactile is an ACT option and needs --state_dim 216')
        # The checkpoint folder keeps its own copy of the frozen encoders.
        shutil.copytree(args['residual_tactile'], os.path.join(ckpt_dir, 'residual_tactile'))
        residual_features = ResidualTactileFeatures(os.path.join(ckpt_dir, 'residual_tactile'))
        policy_config['residual_tactile_dim'] = residual_features.feature_dim

    strong_background_aug = args.get('strong_background_aug', False)
    rgb_aug = args.get('rgb_aug', False)
    if args.get('shadow_aug'):
        if not rgb_aug:
            raise ValueError('--shadow_aug extends --rgb_aug; pass both')
        rgb_aug = RGBAugmentConfig(p_shadow=0.3)
    if args.get('rgb_aug_geometry'):
        if not rgb_aug:
            raise ValueError('--rgb_aug_geometry changes --rgb_aug; pass both')
        rgb_aug = parse_geometry(args['rgb_aug_geometry'], rgb_aug if isinstance(rgb_aug, RGBAugmentConfig) else None)
    mask_aug = args.get('mask_aug', False)
    tactile_aug = parse_tactile_aug(args['tactile_aug']) if args.get('tactile_aug') else False
    if tactile_aug and state_dim != 216:
        raise ValueError('--tactile_aug needs --state_dim 216')
    if args.get('tactile_aug_right'):
        if not tactile_aug:
            raise ValueError('--tactile_aug_right changes --tactile_aug; pass both')
        tactile_aug = replace(tactile_aug, right=parse_tactile_aug(args['tactile_aug_right']))
    empty_pattern = None
    if args.get('tactile_empty_pattern'):
        if state_dim != 216:
            raise ValueError('--tactile_empty_pattern needs --state_dim 216')
        # The checkpoint folder keeps its own copy; evaluators and the robot controller read it from there.
        shutil.copyfile(args['tactile_empty_pattern'], os.path.join(ckpt_dir, EMPTY_PATTERN_FILE))
        empty_pattern = EmptyPattern(os.path.join(ckpt_dir, EMPTY_PATTERN_FILE))
    scene_shift = SceneShift(parse_scene_shift(args['scene_shift']), dataset_dir) if args.get('scene_shift') else False
    if scene_shift and len(camera_names) != 1:
        raise ValueError('--scene_shift is fitted for one camera (src/scene_shift_fit.py); got ' + str(camera_names))
    occlusion_aug = args.get('occlusion_aug', False)
    attention_target = policy_class == 'ACT' and policy_config['attn_guide_weight'] > 0
    geometry_target = policy_class == 'ACT' and policy_config['geom_aux_weight'] > 0
    if attention_target and not 0 < policy_config['attn_guide_goal'] <= 1:
        raise ValueError('--attn_guide_goal must be in (0, 1]')
    if (rgb_aug or mask_aug or occlusion_aug or attention_target or geometry_target or scene_shift) and (image_mode or 'rgb') != 'rgb':
        raise ValueError('--rgb_aug/--mask_aug/--occlusion_aug/--attn_guide_weight/--geom_aux_weight apply to RGB inputs '
                         'only; use them with --image_mode rgb')
    train_dataloader, val_dataloader, stats, _ = load_data(
        dataset_dir, camera_names, batch_size_train, batch_size_val,
        action_horizon=policy_config.get('num_queries', 1), strong_background_aug=strong_background_aug,
        rgb_aug=rgb_aug, mask_aug=mask_aug, num_workers=args.get('num_workers', 4), occlusion_aug=occlusion_aug,
        attention_target=attention_target, geometry_target=geometry_target, tactile_aug=tactile_aug,
        scene_shift=scene_shift, residual_features=residual_features, empty_pattern=empty_pattern)
    if episode_len is None:
        episode_len = int(train_dataloader.dataset.lengths.max())
    if policy_class == 'ACT':
        policy_config.update(training_image_config(image_mode or 'rgb', train_dataloader.dataset))

    init_ckpt = args.get('init_ckpt')
    epoch_offset = 0
    if init_ckpt:
        init_ckpt = Path(init_ckpt).resolve()
        previous = yaml.safe_load(init_ckpt.with_name('config.yaml').read_text())
        for key in ('policy_class', 'state_dim', 'camera_names'):
            if previous[key] != {'policy_class': policy_class, 'state_dim': state_dim, 'camera_names': camera_names}[key]:
                raise ValueError(f'--init_ckpt {key} differs: {previous[key]}')
        for key in ('num_queries', 'hidden_dim', 'dim_feedforward', 'image_mode', 'separate_tactile_token',
                    'residual_tactile_dim', 'plan_prefix_len'):
            if previous['policy_config'].get(key) != policy_config.get(key):
                raise ValueError(f"--init_ckpt policy_config.{key} differs: {previous['policy_config'].get(key)} "
                                 f'vs {policy_config.get(key)}')
        with np.load(init_ckpt.with_name('dataset_stats.npz')) as old:
            for key in ('qpos_mean', 'qpos_std'):
                if not np.allclose(old[key], stats[key]):
                    raise ValueError(f'--init_ckpt was trained with different normalization ({key}); same dataset?')
        # Number epochs after the previous run (unless it was itself a continuation of another one).
        epoch_offset = previous.get('epoch_offset', 0) + previous['num_epochs']
        init_ckpt = str(init_ckpt)

    _config = {
        'init_ckpt': init_ckpt,
        'epoch_offset': epoch_offset,
        'num_epochs': num_epochs,
        'ckpt_dir': ckpt_dir,
        'start_metric_splits': start_metric_splits,
        'strong_background_aug': strong_background_aug,
        'mask_aug': {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(MaskAugmentConfig()).items()}
        if mask_aug else False,
        'mask_aug_regions': sorted(train_dataloader.dataset.region_masks.get(camera_names[0], {}))
        if (mask_aug or occlusion_aug) else [],
        'occlusion_aug': {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(OcclusionAugmentConfig()).items()}
        if occlusion_aug else False,
        'rgb_aug': {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(rgb_aug if isinstance(rgb_aug, RGBAugmentConfig) else RGBAugmentConfig()).items()} if rgb_aug else False,
        'tactile_aug': {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(tactile_aug).items()
                        if k != 'right'} if tactile_aug else False,
        **({'tactile_aug_right': {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(tactile_aug.right).items()
                                  if k not in ('right', 'p')}} if tactile_aug and tactile_aug.right else {}),
        **({'tactile_empty_pattern': str(args['tactile_empty_pattern'])} if empty_pattern else {}),
        'scene_shift': asdict(scene_shift.config) if scene_shift else False,
        **({'residual_tactile': str(args['residual_tactile'])} if residual_features else {}),
        'dataset_dir': dataset_dir,
        'episode_len': episode_len,
        'state_dim': state_dim,
        'policy_class': policy_class,
        'onscreen_render': onscreen_render,
        'policy_config': policy_config,
        'task_name': task_name,
        'seed': args['seed'],
        'temporal_agg': args['temporal_agg'],
        'real_robot': not is_sim,
        'device' : device
    }

    config = dict(**policy_config, **_config)
    if image_mode == UNION_DEPTH_RGB:
        shutil.copyfile(os.path.join(dataset_dir, 'depth.json'), os.path.join(ckpt_dir, 'depth.json'))

    # save config
    yaml_dir = os.path.join(ckpt_dir, 'config.yaml')
    with open(yaml_dir, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

    '''
    if is_eval:
        ckpt_names = [f'policy_best.ckpt']
        results = []
        for ckpt_name in ckpt_names:
            success_rate, avg_return = eval_bc(config, ckpt_name, save_episode=True)
            results.append([ckpt_name, success_rate, avg_return])

        for ckpt_name, success_rate, avg_return in results:
            print(f'{ckpt_name}: {success_rate=} {avg_return=}')
        print()
        exit()
    '''

    # save dataset stats
    stats_path = os.path.join(ckpt_dir, f'dataset_stats.pkl')
    with open(stats_path, 'wb') as f:
        pickle.dump(stats, f)
    with open(stats_path, 'r') as f:
        np.savez(stats_path.replace('.pkl', '.npz'), **stats)

    tracking = nullcontext()
    if args.get('wandb'):
        try:
            import wandb
        except ModuleNotFoundError as exc:
            if exc.name != 'wandb':
                raise
            raise SystemExit('--wandb requires the wandb package: python -m pip install wandb') from exc
        tracking = wandb.init(
            project=os.environ.get('WANDB_PROJECT', 'act'),
            name=os.environ.get('WANDB_NAME', os.path.basename(ckpt_dir)),
            config={**args, **config},
            dir=os.path.abspath(ckpt_dir),
        )

    with tracking as run:
        if run is not None:
            run.define_metric('epoch')
            run.define_metric('train/*', step_metric='epoch')
            run.define_metric('val/*', step_metric='epoch')
            if start_metric_splits:
                run.define_metric('start_metrics/*', step_metric='epoch')
        best_epoch, min_val_loss, best_state_dict = train_bc(train_dataloader, val_dataloader, config, run)
        ckpt_path = os.path.join(ckpt_dir, 'policy_best.ckpt')
        torch.save(best_state_dict, ckpt_path)
        print(f'Best ckpt, val loss {min_val_loss:.6f} @ epoch{best_epoch}')


def config_features(config):
    return (ResidualTactileFeatures(os.path.join(config['ckpt_dir'], 'residual_tactile'))
            if config.get('residual_tactile_dim') else None)


def make_policy(policy_class, config):
    if policy_class == 'ACT':
        policy = ACTPolicy(config, model_argv=[])
    elif policy_class == 'CNNMLP':
        policy = CNNMLPPolicy(config)
    else:
        raise NotImplementedError
    return policy


def make_optimizer(policy_class, policy):
    if policy_class == 'ACT':
        optimizer = policy.configure_optimizers()
    elif policy_class == 'CNNMLP':
        optimizer = policy.configure_optimizers()
    else:
        raise NotImplementedError
    return optimizer


def get_image(ts, camera_names):
    curr_images = []
    for cam_name in camera_names:
        curr_image = rearrange(ts.observation['images'][cam_name], 'h w c -> c h w')
        curr_images.append(curr_image)
    curr_image = np.stack(curr_images, axis=0)
    curr_image = torch.from_numpy(curr_image / 255.0).float().cuda().unsqueeze(0)
    return curr_image


'''def eval_bc(config, ckpt_name, save_episode=True):
    set_seed(1000)
    ckpt_dir = config['ckpt_dir']
    state_dim = config['state_dim']
    real_robot = config['real_robot']
    policy_class = config['policy_class']
    onscreen_render = config['onscreen_render']
    policy_config = config['policy_config']
    camera_names = config['camera_names']
    max_timesteps = config['episode_len']
    task_name = config['task_name']
    temporal_agg = config['temporal_agg']
    onscreen_cam = 'angle'

    # load policy and stats
    ckpt_path = os.path.join(ckpt_dir, ckpt_name)
    policy = make_policy(policy_class, policy_config)
    loading_status = policy.load_state_dict(torch.load(ckpt_path))
    print(loading_status)
    policy.cuda()
    policy.eval()
    print(f'Loaded: {ckpt_path}')
    stats_path = os.path.join(ckpt_dir, f'dataset_stats.pkl')
    with open(stats_path, 'rb') as f:
        stats = pickle.load(f)

    pre_process = lambda s_qpos: (s_qpos - stats['qpos_mean']) / stats['qpos_std']
    post_process = lambda a: a * stats['action_std'] + stats['action_mean']

    # load environment
    if real_robot:
        from aloha_scripts.robot_utils import move_grippers # requires aloha
        from aloha_scripts.real_env import make_real_env # requires aloha
        env = make_real_env(init_node=True)
        env_max_reward = 0
    else:
        from sim_env import make_sim_env
        env = make_sim_env(task_name)
        env_max_reward = env.task.max_reward

    query_frequency = policy_config['num_queries']
    if temporal_agg:
        query_frequency = 1
        num_queries = policy_config['num_queries']

    max_timesteps = int(max_timesteps * 1) # may increase for real-world tasks

    num_rollouts = 50
    episode_returns = []
    highest_rewards = []
    for rollout_id in range(num_rollouts):
        rollout_id += 0
        # ### set task
        # if 'sim_transfer_cube' in task_name:
        #     BOX_POSE[0] = sample_box_pose() # used in sim reset
        # elif 'sim_insertion' in task_name:
        #     BOX_POSE[0] = np.concatenate(sample_insertion_pose()) # used in sim reset

        ts = env.reset()

        ### onscreen render
        if onscreen_render:
            ax = plt.subplot()
            plt_img = ax.imshow(env._physics.render(height=480, width=640, camera_id=onscreen_cam))
            plt.ion()

        ### evaluation loop
        if temporal_agg:
            all_time_actions = torch.zeros([max_timesteps, max_timesteps+num_queries, state_dim]).cuda()

        qpos_history = torch.zeros((1, max_timesteps, state_dim)).cuda()
        image_list = [] # for visualization
        qpos_list = []
        target_qpos_list = []
        rewards = []
        with torch.inference_mode():
            for t in range(max_timesteps):
                ### update onscreen render and wait for DT
                if onscreen_render:
                    image = env._physics.render(height=480, width=640, camera_id=onscreen_cam)
                    plt_img.set_data(image)
                    plt.pause(DT)

                ### process previous timestep to get qpos and image_list
                obs = ts.observation
                if 'images' in obs:
                    image_list.append(obs['images'])
                else:
                    image_list.append({'main': obs['image']})
                qpos_numpy = np.array(obs['qpos'])
                qpos = pre_process(qpos_numpy)
                qpos = torch.from_numpy(qpos).float().cuda().unsqueeze(0)
                qpos_history[:, t] = qpos
                curr_image = get_image(ts, camera_names)

                ### query policy
                if config['policy_class'] == "ACT":
                    if t % query_frequency == 0:
                        all_actions = policy(qpos, curr_image)
                    if temporal_agg:
                        all_time_actions[[t], t:t+num_queries] = all_actions
                        actions_for_curr_step = all_time_actions[:, t]
                        actions_populated = torch.all(actions_for_curr_step != 0, axis=1)
                        actions_for_curr_step = actions_for_curr_step[actions_populated]
                        k = 0.01
                        exp_weights = np.exp(-k * np.arange(len(actions_for_curr_step)))
                        exp_weights = exp_weights / exp_weights.sum()
                        exp_weights = torch.from_numpy(exp_weights).cuda().unsqueeze(dim=1)
                        raw_action = (actions_for_curr_step * exp_weights).sum(dim=0, keepdim=True)
                    else:
                        raw_action = all_actions[:, t % query_frequency]
                elif config['policy_class'] == "CNNMLP":
                    raw_action = policy(qpos, curr_image)
                else:
                    raise NotImplementedError

                ### post-process actions
                raw_action = raw_action.squeeze(0).cpu().numpy()
                action = post_process(raw_action)
                target_qpos = action

                ### step the environment
                ts = env.step(target_qpos)

                ### for visualization
                qpos_list.append(qpos_numpy)
                target_qpos_list.append(target_qpos)
                rewards.append(ts.reward)

            plt.close()
        if real_robot:
            move_grippers([env.puppet_bot_left, env.puppet_bot_right], [PUPPET_GRIPPER_JOINT_OPEN] * 2, move_time=0.5)  # open
            pass

        rewards = np.array(rewards)
        episode_return = np.sum(rewards[rewards!=None])
        episode_returns.append(episode_return)
        episode_highest_reward = np.max(rewards)
        highest_rewards.append(episode_highest_reward)
        print(f'Rollout {rollout_id}\n{episode_return=}, {episode_highest_reward=}, {env_max_reward=}, Success: {episode_highest_reward==env_max_reward}')

        if save_episode:
            save_videos(image_list, DT, video_path=os.path.join(ckpt_dir, f'video{rollout_id}.mp4'))

    success_rate = np.mean(np.array(highest_rewards) == env_max_reward)
    avg_return = np.mean(episode_returns)
    summary_str = f'\nSuccess rate: {success_rate}\nAverage return: {avg_return}\n\n'
    for r in range(env_max_reward+1):
        more_or_equal_r = (np.array(highest_rewards) >= r).sum()
        more_or_equal_r_rate = more_or_equal_r / num_rollouts
        summary_str += f'Reward >= {r}: {more_or_equal_r}/{num_rollouts} = {more_or_equal_r_rate*100}%\n'

    print(summary_str)

    # save success rate to txt
    result_file_name = 'result_' + ckpt_name.split('.')[0] + '.txt'
    with open(os.path.join(ckpt_dir, result_file_name), 'w') as f:
        f.write(summary_str)
        f.write(repr(episode_returns))
        f.write('\n\n')
        f.write(repr(highest_rewards))

    return success_rate, avg_return'''


def forward_pass(data, policy, device='cpu'):
    image_data, qpos_data, action_data, is_pad = (x.to(device) for x in data[:4])
    if len(data) > 4:  # Training batches with --attn_guide_weight / --geom_aux_weight carry their targets.
        extras = {key: value.to(device) for key, value in data[4].items()}
        return policy(qpos_data, image_data, action_data, is_pad, **extras)
    return policy(qpos_data, image_data, action_data, is_pad)


@torch.inference_mode()
def start_metrics(policy, dataset, device, batch_size):
    """Evaluate an independent first action at each of the first five observations."""
    stats = dataset.norm_stats
    counts = np.minimum(dataset.lengths - 1, 5)
    episodes, steps = np.nonzero(np.arange(5) < counts[:, None])
    predictions = []
    for start in range(0, len(steps), batch_size):
        batch = slice(start, start + batch_size)
        idx, t = episodes[batch], steps[batch]
        qpos = dataset.policy_state(dataset.joints[idx, t], idx, t)
        pixels = np.stack([images[idx, t] for images in dataset.images.values()], axis=1)
        images = torch.as_tensor(pixels, device=device).permute(0, 1, 4, 2, 3).float() / 255
        states = torch.as_tensor(qpos, dtype=torch.float32, device=device)
        predictions.append(policy(states, images)[:, 0, :18].cpu().numpy())
    predicted = np.concatenate(predictions) * stats['action_std'][:18] + stats['action_mean'][:18]

    next_j4 = dataset.joints[episodes, steps + 1, 3]
    j4_errors = np.rad2deg(np.abs(predicted[:, 3] - next_j4))
    episode_mae = np.bincount(episodes, weights=j4_errors) / counts
    # Left J1-J7, left fingers, right J1-J7, right fingers.
    arms = [*range(7), *range(9, 16)]
    initial_delta = predicted[steps == 0][:, arms] - dataset.joints[:, 0, :][:, arms]
    passed = (np.abs(initial_delta) <= np.deg2rad(5)).all(axis=1)
    return {'first5_left_j4_mae_deg': float(episode_mae.mean()),
            'initial_arm14_pass_pct': float(100 * passed.mean()),
            'passed_episodes': int(passed.sum()), 'episodes': len(counts)}


def train_bc(train_dataloader, val_dataloader, config, run=None):
    num_epochs = config['num_epochs']
    ckpt_dir = config['ckpt_dir']
    seed = config['seed']
    policy_class = config['policy_class']
    # policy_config = config['policy_config']
    device = config['device']

    set_seed(seed)

    policy = make_policy(policy_class, config)
    offset = config.get('epoch_offset', 0)
    if config.get('init_ckpt'):
        # Continue from saved weights. The optimizer (AdamW, constant lr) starts fresh: its moment
        # estimates rebuild within a few hundred steps.
        # A new auxiliary head (--geom_aux_weight on a checkpoint trained without it) starts from its own
        # initialization; every other weight must match.
        missing, unexpected = policy.load_state_dict(
            torch.load(config['init_ckpt'], map_location='cpu', weights_only=True), strict=False)
        missing = [k for k in missing if not k.startswith('geom_head.')]
        if missing or unexpected:
            raise RuntimeError(f'--init_ckpt weights do not match: missing {missing}, unexpected {unexpected}')
        print(f"Initialized from {config['init_ckpt']}; epochs are numbered from {offset}")
    policy.to(device)
    optimizer = make_optimizer(policy_class, policy)

    metric_datasets = {}
    for split in config.get('start_metric_splits', []):
        if split == 'train':
            metric_datasets[split] = train_dataloader.dataset
        elif split == 'test':
            metric_datasets[split] = val_dataloader.dataset
        else:
            metric_datasets[split] = EpisodicDataset(config['dataset_dir'], config['camera_names'],
                                                      train_dataloader.dataset.norm_stats, split,
                                                      residual_features=config_features(config),
                                                      empty_pattern=checkpoint_pattern(config['ckpt_dir'], config))

    train_history = []
    validation_history = []
    min_val_loss = np.inf
    best_ckpt_info = None
    for epoch in tqdm(range(num_epochs)):
        print(f'\nEpoch {epoch}')
        # validation
        with torch.inference_mode():
            policy.eval()
            epoch_dicts = []
            for batch_idx, data in enumerate(val_dataloader):
                forward_dict = forward_pass(data, policy, device=device)
                epoch_dicts.append(forward_dict)
            epoch_summary = compute_dict_mean(epoch_dicts)
            validation_history.append(epoch_summary)

            epoch_val_loss = epoch_summary['loss']
            if epoch_val_loss < min_val_loss:
                min_val_loss = epoch_val_loss
                best_ckpt_info = (epoch, min_val_loss, deepcopy(policy.state_dict()))
                if run is not None:
                    run.summary.update({'best_epoch': epoch, 'best_val_loss': min_val_loss.item()})
        print(f'Val loss:   {epoch_val_loss:.5f}')
        summary_string = ''
        for k, v in epoch_summary.items():
            summary_string += f'{k}: {v.item():.3f} '
        print(summary_string)

        # training
        policy.train()
        optimizer.zero_grad()
        for batch_idx, data in enumerate(train_dataloader):
            forward_dict = forward_pass(data, policy, device=device)
            # backward
            loss = forward_dict['loss']
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            train_history.append(detach_dict(forward_dict))
        epoch_summary = compute_dict_mean(train_history[(batch_idx+1)*epoch:(batch_idx+1)*(epoch+1)])
        # The history is only plotted from here on: host floats instead of GPU scalars (~2 GB of host memory per 20000 epochs).
        host_history(train_history, (batch_idx+1)*epoch)
        host_history(validation_history, epoch)
        epoch_train_loss = epoch_summary['loss']
        tracked = {}
        if metric_datasets:
            policy.eval()
            path = os.path.join(ckpt_dir, 'start_metrics.csv')
            with open(path, 'a', newline='') as file:
                for split, dataset in metric_datasets.items():
                    metrics = start_metrics(policy, dataset, device, train_dataloader.batch_size)
                    row = {'epoch': epoch + offset, 'split': split, **metrics}
                    writer = csv.DictWriter(file, fieldnames=row.keys())
                    if file.tell() == 0:
                        writer.writeheader()
                    writer.writerow(row)
                    print(f"{split}: first5 J4 MAE {metrics['first5_left_j4_mae_deg']:.3f} deg, "
                          f"arm14 pass {metrics['passed_episodes']}/{metrics['episodes']} "
                          f"({metrics['initial_arm14_pass_pct']:.2f}%)")
                    tracked.update({f'start_metrics/{split}_{key}': value for key, value in metrics.items()})
        if run is not None:
            run.log({
                'epoch': epoch + offset,
                **tracked,
                **{f'train/{key}': value.item() for key, value in epoch_summary.items()},
                **{f'val/{key}': value.item() for key, value in validation_history[-1].items()},
            }, step=epoch + offset)
        print(f'Train loss: {epoch_train_loss:.5f}')
        summary_string = ''
        for k, v in epoch_summary.items():
            summary_string += f'{k}: {v.item():.3f} '
        print(summary_string)

        if epoch % 1000 == 0 and epoch != 0:
            ckpt_path = os.path.join(ckpt_dir, f'policy_epoch_{epoch + offset}_seed_{seed}.ckpt')
            torch.save(policy.state_dict(), ckpt_path)
            plot_history(train_history, validation_history, epoch, ckpt_dir, seed)

    ckpt_path = os.path.join(ckpt_dir, f'policy_last.ckpt')
    torch.save(policy.state_dict(), ckpt_path)

    best_epoch, min_val_loss, best_state_dict = best_ckpt_info
    ckpt_path = os.path.join(ckpt_dir, f'policy_epoch_{best_epoch + offset}_seed_{seed}.ckpt')
    torch.save(best_state_dict, ckpt_path)
    print(f'Training finished:\nSeed {seed}, val loss {min_val_loss:.6f} at epoch {best_epoch + offset}')

    # save training curves
    plot_history(train_history, validation_history, num_epochs, ckpt_dir, seed)

    return best_ckpt_info


def host_history(history, start):
    """Replace the scalar tensors of history[start:] by numpy scalars, in place (the summaries keep their tensors)."""
    if history[start:]:
        keys = list(history[start])
        values = torch.stack([row[k].detach() for row in history[start:] for k in keys]).cpu().numpy()
        for i in range(start, len(history)):
            history[i] = dict(zip(keys, values[(i - start) * len(keys):(i - start + 1) * len(keys)]))


def plot_history(train_history, validation_history, num_epochs, ckpt_dir, seed):
    # save training curves
    for key in train_history[0]:
        plot_path = os.path.join(ckpt_dir, f'train_val_{key}_seed_{seed}.png')
        plt.figure()
        train_values = [summary[key].item() for summary in train_history]
        plt.plot(np.linspace(0, num_epochs-1, len(train_history)), train_values, label='train')
        if validation_history and key in validation_history[0]:  # attn_* terms exist in training only
            val_values = [summary[key].item() for summary in validation_history]
            plt.plot(np.linspace(0, num_epochs-1, len(validation_history)), val_values, label='validation')
        # plt.ylim([-0.1, 1])
        plt.tight_layout()
        plt.legend()
        plt.title(key)
        plt.savefig(plot_path)
        plt.close()
    print(f'Saved plots to {ckpt_dir}')


def training_parser():
    parser = argparse.ArgumentParser()
    # parser.add_argument('--eval', action='store_true')
    parser.add_argument('--onscreen_render', action='store_true')
    parser.add_argument('--ckpt_dir', action='store', type=str, help='ckpt_dir', default='./log')
    parser.add_argument('--dataset_dir', action='store', type=str, help='dataset_dir', default=None)
    parser.add_argument('--episode_len', type=int, default=None,
                        help='Rollout length in the saved config (default: longest training episode)')
    parser.add_argument('--state_dim', action='store', type=int, default=None)
    parser.add_argument('--policy_class', action='store', type=str, help='policy_class, capitalize', default='ACT')
    parser.add_argument('--task_name', action='store', type=str, help='task_name', default=None)
    parser.add_argument('--batch_size', action='store', type=int, help='batch_size', default=10)
    parser.add_argument('--seed', action='store', type=int, help='seed', default=0)
    parser.add_argument('--num_epochs', action='store', type=int, help='num_epochs', default=5000)
    parser.add_argument('--wandb', action='store_true', help='Log training history to Weights & Biases')
    parser.add_argument('--strong_background_aug', action='store_true',
                        help='Use stronger luminance noise and blending inside training background masks')
    parser.add_argument('--init_ckpt', type=Path,
                        help='Continue training from these weights (e.g. a previous policy_last.ckpt); '
                             '--num_epochs then counts additional epochs')
    parser.add_argument('--num_workers', type=int, default=4, help='Training DataLoader workers')
    parser.add_argument('--mask_aug', action='store_true',
                        help='Mask-guided recoloring of garment/body (and background if a robot mask exists); '
                             'needs camera_right_{sock,foot}.packbits.npy, see src/mask_augment.py')
    parser.add_argument('--attn_guide_weight', type=float, default=0.0,
                        help='Stage D-2: weight of the attention-guidance loss on decoder layer 1 cross-attention '
                             '(0 = off; try 0.05). Needs camera_right_{sock,foot,gripper}.packbits.npy')
    parser.add_argument('--attn_guide_goal', type=float, default=0.5,
                        help='D-2 hinge: no loss once this share of image attention is on the target tokens')
    parser.add_argument('--attn_guide_min_cover', type=float, default=0.1,
                        help='D-2: a token is a target when the protected region covers this fraction of its cell')
    parser.add_argument('--proprio_dropout', type=float, default=0.0,
                        help='Training only: per sample, zero the decoder state token (joint angles + torques; '
                             'all of the state without --separate_tactile_token) with this probability, so the '
                             'image must carry the decision (try 0.3). The CVAE encoder keeps the full state')
    parser.add_argument('--tactile_dropout', type=float, default=0.0,
                        help='Training only: the same for the tactile token (needs --separate_tactile_token)')
    parser.add_argument('--tactile_aug', nargs='?', const='default',
                        help='Training only: tactile contact-strength augmentation (src/tactile_augment.py): per '
                             'gripper contact gain, per-taxel footprint gain and baseline offset, applied to the '
                             'observation and the action chunk alike. Bare flag = measured defaults, or e.g. '
                             '"p=0.8,gain=0.3:1.6,taxel_sd=1.0,offset_scale=1.5" (size with src/tactile_alignment.py)')
    parser.add_argument('--tactile_aug_right',
                        help='Training only, with --tactile_aug: other settings for the right gripper, e.g. '
                             '"gain=1:1,taxel_sd=0,offset_scale=1.5" (baseline offset only); unset keys take the '
                             'defaults of --tactile_aug, not its values')
    parser.add_argument('--tactile_empty_pattern', type=Path,
                        help='src/tactile_empty_pattern.py output: remove the empty-close contact pattern of the '
                             'gripper(s) in the file from every state (training, evaluators and robot read the copy in the checkpoint folder)')
    parser.add_argument('--residual_tactile', type=Path,
                        help='Folder of src/pretrain_residual_tactile.py (left.pt, right.pt): add one token per gripper '
                             'with its frozen residual tactile feature; the other inputs stay')
    parser.add_argument('--plan_prefix_len', type=int, default=0,
                        help='Give the policy the first steps of the plan in execution (command channels of the '
                             'previous chunk, one token per step, at most this many; try 15) so that the new chunk '
                             'continues it. Training takes them from the teacher chunk (src/policy.py). 0 = off')
    parser.add_argument('--plan_prefix_drop', type=float, default=0.3,
                        help='With --plan_prefix_len: share of training samples without any plan, so that the '
                             'chunk still comes from the image and the state alone')
    parser.add_argument('--scene_shift', nargs='?', const='default',
                        help='Training only: move the person and the garment (and an arm holding it) in the image and '
                             'relabel the arm targets to grasp the same garment point (src/scene_shift.py). Needs '
                             '<dataset_dir>/scene_shift_fit.npz from src/scene_shift_fit.py and the sock/foot/robot/'
                             'gripper masks. Bare flag = fitted ranges, or e.g. "p=0.5,dx=6,dy=23,min_lead=10"')
    parser.add_argument('--geom_aux_weight', type=float, default=0.0,
                        help='Weight of the auxiliary garment-geometry loss: a head predicts the sock centroid, the '
                             'opening and the gripper -> opening offsets (src/geometry_target.py) from the image '
                             'tokens (0 = off; try 1.0). Needs camera_right_{sock,foot,gripper}.packbits.npy')
    parser.add_argument('--geom_aux_source', choices=('backbone', 'memory'), default='backbone',
                        help='Image tokens the geometry head reads: backbone = projected ResNet features (image '
                             'only); memory = transformer-encoder output (also mixed with the latent and state)')
    parser.add_argument('--occlusion_aug', action='store_true',
                        help='Stage C-2: random erasing and distractor objects outside the gripper and the '
                             'garment-body contact zone; needs camera_right_{sock,foot,gripper}.packbits.npy')
    parser.add_argument('--shadow_aug', action='store_true',
                        help='With --rgb_aug: also cast random soft shadows (p=0.3)')
    parser.add_argument('--rgb_aug', action='store_true',
                        help='Mask-free RGB augmentation (shift/rotate/scale, color, blur/noise/JPEG); see src/rgb_augment.py')
    parser.add_argument('--rgb_aug_geometry',
                        help='With --rgb_aug: replace the shift/rotate/scale ranges, e.g. "shift_x=4.9,shift_up=3.3,'
                             'shift_down=3.3,rotate_deg=1.15,scale=0.979:1.021,anchor=0.5:0.5". Size them to the '
                             'measured camera-to-robot misalignment with src/camera_alignment.py')
    parser.add_argument('--start_metric_splits', nargs='+', choices=['train', 'test', 'eval'],
                        help='Record first-five J4 MAE and initial 14-arm-joint pass rate after each epoch')
    parser.add_argument('--lr', action='store', type=float, help='lr', default=1e-5)

    # for ACT
    parser.add_argument('--separate_tactile_token', action='store_true',
                        help='Embed tactile input separately from joint angles and torques (state_dim 36 or 216)')
    parser.add_argument('--kl_weight', action='store', type=int, help='KL Weight', default=10)
    parser.add_argument('--chunk_size', action='store', type=int, help='chunk_size', default=100)
    parser.add_argument('--image_mode', choices=tuple(ACTIVE_CHANNELS),
                        help='ACT image channels (default: %(default)s). Match the mode to the input dataset.')
    parser.add_argument('--hidden_dim', action='store', type=int, help='hidden_dim', default=512)
    parser.add_argument('--dim_feedforward', action='store', type=int, help='dim_feedforward', default=3200)
    parser.add_argument('--temporal_agg', action='store_true')
    parser.add_argument('--device', action='store', type=int, default=0)
    
    return parser


if __name__ == '__main__':
    main(vars(training_parser().parse_args()))
