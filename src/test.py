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
import yaml
import csv


from imitate_episodes import make_policy
from utils import set_seed # helper functions

import IPython
e = IPython.embed

# argument parser
parser = argparse.ArgumentParser()
parser.add_argument("--ckpt_path", type=str)
parser.add_argument("--mode", type=str, default="test")
parser.add_argument("--idx", type=int, default=0)
parser.add_argument("--output", choices=('image', 'video'), default='video')
parser.add_argument("--device", type=int, default=0)

args = parser.parse_args()

if args.device >= 0:
        device = 'cuda:{}'.format(args.device)
else:
    device = 'cpu'

with open(os.path.join(os.path.split(args.ckpt_path)[0], 'config.yaml')) as f:
    config = yaml.safe_load(f)
config['device'] = device

mode = args.mode
idx = args.idx

# load dataset
images = []
for cam_name in config['camera_names']:
    images.append(np.load('{}/{}/{}.npy'.format(config['dataset_dir'], mode, cam_name))[idx])
images = np.array(images)
print(images.shape) # (2, 215, 240, 320, 3)
episode_len = images.shape[1]
robot_states = np.load('{}/{}/robot_states.npy'.format(config['dataset_dir'], mode))[idx] # TODO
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

query_frequency = config['num_queries']
if config['temporal_agg']:
    query_frequency = 1
    num_queries = config['num_queries']


# Inference
if config['temporal_agg']:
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
        if config['temporal_agg']:
            all_time_actions[loop_ct, loop_ct:loop_ct+num_queries] = all_actions 
            # all_time_actions.shape = (215, 315, 36)
            # all_time_actions[loop_ct, loop_ct:loop_ct+num_queries] = [36]
            actions_for_curr_step = all_time_actions[:, loop_ct]
            actions_populated = torch.all(actions_for_curr_step != 0, axis=1)
            actions_for_curr_step = actions_for_curr_step[actions_populated]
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
fig, axes = plt.subplots(2, 3, figsize=(12, 8), dpi=60)
line_colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'cyan', 'magenta', 'yellow', 'black', 'olive', 'lime']
        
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
    # **関節角度のプロット**
    axes[1, 0].set_ylim(-2.0, 3.0)
    axes[1, 0].set_xlim(0, T)
    # target_qpos.shape = (215, 36)
    for joint_idx in range(14):
        axes[1, 0].plot(robot_states[1:, joint_idx], linestyle="dashed",
                        color=line_colors[joint_idx % len(line_colors)])
    for joint_idx in range(14):
        axes[1, 0].plot(np.arange(i + 1), target_qpos[: i + 1, joint_idx],
                        color=line_colors[joint_idx % len(line_colors)])
    axes[1, 0].set_xlabel("Step")
    axes[1, 0].set_title("Joint Angles")

    # **関節トルクのプロット**
    axes[1, 1].set_ylim(-10.0, 80.0)
    axes[1, 1].set_xlim(0, T)
    for joint_idx in range(14):
        axes[1, 1].plot(robot_states[1: , joint_idx + 14], linestyle="dashed",
                        color=line_colors[joint_idx % len(line_colors)])
    for joint_idx in range(14):
        axes[1, 1].plot(np.arange(i + 1), target_qpos[: i + 1, joint_idx + 14], 
                        color=line_colors[joint_idx % len(line_colors)])
    axes[1, 1].set_xlabel("Step")
    axes[1, 1].set_title("Joint Torques")
    
    # **触覚情報のプロット**
    axes[1, 2].set_ylim(0.0, 130.0)
    axes[1, 2].set_xlim(0, T)
    for joint_idx in range(8):
        axes[1, 2].plot(robot_states[1:, joint_idx + 28], linestyle="dashed",
                        color=line_colors[joint_idx % len(line_colors)])
    for joint_idx in range(8):
        axes[1, 2].plot(np.arange(i + 1), target_qpos[: i + 1, joint_idx + 28], 
                        color=line_colors[joint_idx % len(line_colors)])
    axes[1, 2].set_xlabel("Step")
    axes[1, 2].set_title("Joint Tactiles")

tag = os.path.split((os.path.split(args.ckpt_path)[0]))[1]
epoch = os.path.splitext(os.path.basename(args.ckpt_path))[0]

if args.output == 'video':
    # fig, ax = plt.subplots(1, camera_num + 1, figsize=(12, 5), dpi=60)
    plt.suptitle('temporal ensenble: {}, num_queries: {}'.format(config['temporal_agg'], config['num_queries']))
    ani = anim.FuncAnimation(fig, anim_update, frames=T)
    ani.save("./output/test/{}_{}_{}_{}.mp4".format(tag, epoch, mode, idx), fps=10, writer="ffmpeg")
    plt.close(fig)
else:
    # plot image
    plt.xlim(0,nloop - 1)
    plt.plot(robot_states[1:], linestyle='dashed', c='k')
    plt.plot(target_qpos[:-1])
    plt.title('temporal ensenble: {}, num_queries: {}'.format(config['temporal_agg'], config['num_queries']))
    plt.savefig('./output/{}_{}_{}_{}.png'.format(tag, epoch, mode, idx))
    plt.close(fig)