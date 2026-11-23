#
# Copyright (c) Since 2023 Ogata Laboratory, Waseda University
#
# Released under the AGPL license.
# see https://www.gnu.org/licenses/agpl-3.0.txt
#

import os
import torch
import argparse
import numpy as np
import matplotlib.pylab as plt
import matplotlib.animation as anim
from matplotlib.lines import Line2D
import yaml
import csv


from imitate_episodes import make_policy
from utils import episode_lengths, set_seed

import IPython
e = IPython.embed

# argument parser
parser = argparse.ArgumentParser()
parser.add_argument("--ckpt_path", type=str)
parser.add_argument("--mode", type=str, default="test")
parser.add_argument("--idx", type=int, default=0)
parser.add_argument("--output", choices=('image', 'video'), default='video')
parser.add_argument("--device", type=int, default=0)
inference_mode = parser.add_mutually_exclusive_group()
inference_mode.add_argument("--temporal_agg", action="store_true",
                            help="Enable temporal ensembling during offline inference")
inference_mode.add_argument("--adoption_length", type=int, metavar="N",
                            help="Use the first N actions per query, with temporal ensembling off")

args = parser.parse_args()

if args.device >= 0:
        device = 'cuda:{}'.format(args.device)
else:
    device = 'cpu'

with open(os.path.join(os.path.split(args.ckpt_path)[0], 'config.yaml')) as f:
    config = yaml.safe_load(f)
config['device'] = device
query_frequency = config['num_queries']
temporal_agg = args.temporal_agg or config['temporal_agg']
if args.adoption_length is not None:
    if not 1 <= args.adoption_length <= config['num_queries']:
        parser.error(f"--adoption_length must be between 1 and {config['num_queries']}")
    query_frequency = args.adoption_length
    temporal_agg = False

mode = args.mode
idx = args.idx

# load dataset
split_dir = os.path.join(config['dataset_dir'], mode)
all_states = np.load(os.path.join(split_dir, 'robot_states.npy'), mmap_mode='r')
episode_len = episode_lengths(split_dir, all_states)[idx]
robot_states = all_states[idx, :episode_len]
images = np.stack([np.load(os.path.join(split_dir, f'{cam}.npy'), mmap_mode='r')[idx, :episode_len]
                   for cam in config['camera_names']])
print(images.shape) # (2, 215, 240, 320, 3)
robot_state_dim = robot_states.shape[-1] # 4

# define model
set_seed(1)
# command line parameters
policy_class = config['policy_class']

policy = make_policy(policy_class, config)
policy.load_state_dict(torch.load(args.ckpt_path, map_location=torch.device(device)))
policy.eval()

# load stats
stats_path = os.path.join(os.path.split(args.ckpt_path)[0], f'dataset_stats.npz')
stats = np.load(stats_path)

pre_process = lambda s_qpos: (s_qpos - stats['qpos_mean']) / stats['qpos_std']
post_process = lambda a: a * stats['action_std'] + stats['action_mean']

if temporal_agg:
    query_frequency = 1
    num_queries = config['num_queries']


# Inference
if temporal_agg:
    # episode_len:215
    # num_queries:100
    # robot_state_dim:36
    all_time_actions = torch.zeros([episode_len, episode_len+num_queries, robot_state_dim]).to(device) # (215, 315, 36)
target_qpos_list = []
nloop = episode_len # 215
output_dir = os.path.join("output","test")
os.makedirs(output_dir, exist_ok=True)
with torch.inference_mode():
    for loop_ct in range(nloop):
        # load data and normalization
        img_t = images[:,loop_ct].transpose(0, 3, 1, 2) 
        img_t = torch.from_numpy(img_t / 255.0).float().to(device).unsqueeze(0) # (B,CameraNum,C,H,W)
        joint_t = robot_states[loop_ct]
        joint_t = pre_process(joint_t)
        joint_t = torch.from_numpy(joint_t).float().to(device).unsqueeze(0) # (B, Dim)
        # prediction
        if loop_ct % query_frequency == 0: # TODO query_frequency==1 より常all_action更新
            all_actions = policy(joint_t, img_t) #(1, 100, 36)
        if temporal_agg:
            all_time_actions[loop_ct, loop_ct:loop_ct+num_queries] = all_actions 
            # all_time_actions.shape = (215, 315, 36)
            # all_time_actions[loop_ct, loop_ct:loop_ct+num_queries] = [36]
            first_query = max(0, loop_ct - num_queries + 1)
            actions_for_curr_step = all_time_actions[first_query:loop_ct + 1, loop_ct]
            k = 0.01
            exp_weights = np.exp(-k * np.arange(len(actions_for_curr_step)))
            exp_weights = exp_weights / exp_weights.sum()
            exp_weights = torch.from_numpy(exp_weights).to(device).unsqueeze(dim=1)
            raw_action = (actions_for_curr_step * exp_weights).sum(dim=0, keepdim=True)
            
        else:
            raw_action = all_actions[:, loop_ct % query_frequency] # (1, 36)
        # denormalization
        raw_action = raw_action.squeeze(0).cpu().detach().numpy()
        action = post_process(raw_action)
        target_qpos = action
        #filename = os.path.join("output","test", "pred_joint.csv")
        #with open(filename, 'a', newline='') as csvfile:
        #    writer = csv.writer(csvfile) 
        #    if isinstance(target_qpos, torch.Tensor):
        #        writer.writerow(target_qpos.detach().numpy())
        #    else:
        #        writer.writerow(target_qpos)

        # append data
        target_qpos_list.append(target_qpos)
        
        print("loop_ct:{}, target_qpos:{}".format(loop_ct, target_qpos))

target_qpos = np.array(target_qpos_list)
joint_count = {216: 18, 36: 14}.get(robot_state_dim)
joint_colors = plt.get_cmap('tab20').colors
joint_key = [Line2D([], [], color=joint_colors[ch], label=str(ch))
             for ch in range(joint_count or 0)]
line_colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'cyan', 'magenta', 'yellow', 'black', 'olive', 'lime']


def plot_joint_traces(ax, measured_steps, measured, predicted_steps, predicted, channels):
    for ch in channels:
        color = joint_colors[ch]
        ax.plot(measured_steps, measured[:, ch], color=color, linestyle='-', linewidth=1.3)
        ax.plot(predicted_steps, predicted[:, ch], color=color, linestyle=':', linewidth=1.8)
        
# カメラの数とシミュレーションの時間長を取得
T = len(robot_states)
camera_num = len(config['camera_names'])
# アニメーション更新関数
def anim_update(i):
    for ax in axes.ravel():
        ax.cla()
    # import ipdb; ipdb.set_trace()

    # **カメラ画像をプロット**
    # images.shape = (2,215,240,320,3)
    for camera_id in range(camera_num):
        axes[0, camera_id].imshow(images[camera_id, i, :, :, ::-1][..., ::-1])
        axes[0, camera_id].axis("off")
        axes[0, camera_id].set_title(config['camera_names'][camera_id])
    
    axes[0,1].axis("off")
    axes[0,2].axis("off")
    count = joint_count or 14
    for ax, offset, title in ((axes[1, 0], 0, 'Joint Angles'),
                              (axes[1, 1], count, 'External Torque')):
        columns = slice(offset, offset + count)
        plot_joint_traces(ax, np.arange(T - 1), robot_states[1:, columns],
                          np.arange(i + 1), target_qpos[:i + 1, columns], range(count))
        ax.set(xlim=(0, T), xlabel='Step', title=title)
    if joint_key:
        axes[0, 2].legend(handles=joint_key, title='Joint channel (0-based)\nMeasured: solid   Predicted: dotted',
                          loc='center', ncol=3, fontsize='small')
    
    # **触覚情報のプロット**
    axes[1, 2].set_ylim(0.0, 130.0)
    axes[1, 2].set_xlim(0, T)
    for joint_idx in range(8):
        axes[1, 2].plot(robot_states[1:, joint_idx + 2 * count], linestyle="dashed",
                        color=line_colors[joint_idx % len(line_colors)])
    for joint_idx in range(8):
        axes[1, 2].plot(np.arange(i + 1), target_qpos[: i + 1, joint_idx + 2 * count],
                        color=line_colors[joint_idx % len(line_colors)])
    axes[1, 2].set_xlabel("Step")
    axes[1, 2].set_title("Joint Tactiles")

tag = os.path.split((os.path.split(args.ckpt_path)[0]))[1]
epoch = os.path.splitext(os.path.basename(args.ckpt_path))[0]
mode_label = mode.replace(os.sep, '_')
output_name = f'{tag}_{epoch}_{mode_label}_{idx}'
if temporal_agg:
    output_name += '_temporal_agg'
elif args.adoption_length is not None:
    output_name += f'_adopt{query_frequency}'
plot_title = (f'{mode} episode {idx} | {epoch} | prediction length {config["num_queries"]}'
              f' | temporal ensemble {"on" if temporal_agg else "off"}')
if not temporal_agg:
    plot_title += f' | adoption length {query_frequency}'

if args.output == 'video':
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), dpi=60)
    fig.suptitle(plot_title)
    ani = anim.FuncAnimation(fig, anim_update, frames=T)
    ani.save(f"./output/test/{output_name}.mp4", fps=10, writer="ffmpeg")
    plt.close(fig)
else:
    # Known preprocessing layouts: sock data (18 + 18 + 180) and legacy (14 + 14 + 8).
    if joint_count is None:
        groups = [('Robot state', slice(None))]
    else:
        groups = [
            ('Joint angles', slice(0, joint_count)),
            ('External torque', slice(joint_count, 2 * joint_count)),
            ('Tactile', slice(2 * joint_count, None)),
        ]

    fig, axes = plt.subplots(len(groups), 3, squeeze=False, sharex=True,
                             figsize=(16, 3.2 * len(groups)), constrained_layout=True)
    fig.suptitle(plot_title)
    measured_color, predicted_color = '#17638a', '#c75615'
    # The action at step t predicts the recorded state at step t + 1.
    steps = np.arange(1, T)
    for (overview, detail, errors), (name, columns) in zip(axes, groups):
        measured = robot_states[1:, columns]
        predicted = target_qpos[:-1, columns]
        num_channels = measured.shape[1]
        overview.set_ylabel(name)
        overview.set_title(f'All {num_channels} channels')
        if not steps.size:
            detail.set_title('No next-step observation')
            continue

        abs_error = np.abs(predicted - measured)
        channel_mae = abs_error.mean(axis=0)
        worst = int(channel_mae.argmax())
        if name in ('Joint angles', 'External torque'):
            plot_joint_traces(overview, steps, measured, steps, predicted, range(num_channels))
            plot_joint_traces(detail, steps, measured, steps, predicted, [worst])
            if name == 'Joint angles':
                overview.legend(handles=joint_key, title='Joint channel (0-based)', ncol=6,
                                loc='upper center', bbox_to_anchor=(0.5, -0.02), fontsize='small')
        else:
            for ax, observed, forecast in ((overview, measured, predicted),
                                           (detail, measured[:, worst], predicted[:, worst])):
                alpha = 0.45 if ax is overview else 1.0
                ax.plot(steps, observed, color=measured_color, alpha=alpha)
                ax.plot(steps, forecast, '--', color=predicted_color, alpha=alpha)
        for ax in (overview, detail):
            ax.grid(alpha=0.2)
        detail.legend(detail.lines[:2], ['Measured', 'Predicted'], loc='best', fontsize='small')
        detail.fill_between(steps, measured[:, worst], predicted[:, worst], color='gray', alpha=0.18)
        detail.set_title(f'Highest MAE: channel {worst} ({channel_mae[worst]:.3g})')

        heatmap = errors.imshow(abs_error.T, origin='lower', aspect='auto', interpolation='nearest',
                                extent=(0.5, T - 0.5, -0.5, num_channels - 0.5),
                                cmap='magma', vmin=0)
        errors.set_title(f'Absolute error | overall MAE {abs_error.mean():.3g}')
        errors.set_ylabel('Channel (0-based)')
        fig.colorbar(heatmap, ax=errors)
    for ax in axes[-1]:
        ax.set_xlabel('Target step')
    fig.savefig(f'./output/{output_name}.png', dpi=140)
    plt.close(fig)
