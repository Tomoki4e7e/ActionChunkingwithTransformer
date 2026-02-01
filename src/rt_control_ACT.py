#!/usr/bin/env python3
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as anim
import yaml
import torch
import argparse
import cv2
import time
import csv

# ROS
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import  Image
from torobo_sensor_msgs.msg import ToroboState
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectoryPoint, JointTrajectory

# added for ACT
from imitate_episodes import make_policy
from utils import set_seed # helper functions

import IPython
e = IPython.embed

cv_image_right = None
cv_image_left = None
# Topic 
TOPIC_NAME_position = '/torobo/online_joint_upperarm_trajectory_controller/command'
TOPIC_NAME_impedance = '/torobo/online_joint_lowerarm_impedance_controller/command'


class RTControl:
    def __init__(self, ckpt_path, control_freq, inference_freq, device):

        # Publisher
        self.pub_pos = rospy.Publisher(TOPIC_NAME_position, JointTrajectory, queue_size=1, latch=True)
        self.pub_imp = rospy.Publisher(TOPIC_NAME_impedance, JointTrajectory, queue_size=1, latch=True)
        # Subscriber
        try:
            rospy.Subscriber("/torobo/head/see3cam_right/camera/color/image_raw", Image, self.camera_right_callback)
            rospy.Subscriber("/torobo/head/see3cam_left/camera/color/image_raw", Image, self.camera_left_callback)
            rospy.Subscriber("/torobo/torobo_states", ToroboState, self.AngleSensorCallback)
            rospy.Subscriber("/torobo/gpio_state_controller/analog_io",Float64MultiArray,self.TouchSensorCallback)
        except rospy.ROSInterruptException :
            sys.exit()
        
        # parameter
        with open(os.path.join(os.path.split(ckpt_path)[0], 'config.yaml')) as f:
            self.config = yaml.safe_load(f)
        self.config['device'] = device
        self.device = device
        # initialize ros node
        self.inference_freq = inference_freq
        self.control_freq = control_freq
        self.exptime = 60 / int(inference_freq/ 10)
        self.r = rospy.Rate(control_freq)
        
        # load model
        set_seed(1)
        self.policy = make_policy(self.config['policy_class'], self.config)
        loading_status = self.policy.load_state_dict(torch.load(ckpt_path, map_location=torch.device(device)))
        print(loading_status)
        self.policy.to(device)
        self.policy.eval()
        
        # joint_parameter
        self.joint_rate = 0.8
        self.smoothnum = 10
        

        # load stats
        stats_path = os.path.join(os.path.split(ckpt_path)[0], 'dataset_stats.npz')
        stats = np.load(stats_path)

        # pre, post process
        self.pre_process = lambda s_qpos: (s_qpos - stats['qpos_mean']) / stats['qpos_std']
        self.post_process = lambda a: a * stats['action_std'] + stats['action_mean']

        self.query_frequency = self.config['num_queries']
        if self.config['temporal_agg']:
            self.query_frequency = 1    
        
        save_time = time.strftime("%Y%m%d_%H%M")
        self.save_dir = os.path.join(".","act","output","online", save_time)
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
        self.right_img_save_dir = os.path.join(self.save_dir, "right_image")
        if not os.path.exists(self.right_img_save_dir):
            os.makedirs(self.right_img_save_dir)
        self.left_img_save_dir = os.path.join(self.save_dir, "left_image")
        if not os.path.exists(self.left_img_save_dir):
            os.makedirs(self.left_img_save_dir)
    
    
    def TouchSensorCallback(self,data):
        global tactile
        tac = data.data
        tactile = tuple(tac[53:57] + tac[94:98])

    def AngleSensorCallback(self,data):
        global angle
        global torque
        ang = data.link_position
        tor = data.link_effort
        ang = np.array(ang)
        tor = np.array(tor)
        angle = np.concatenate((ang[10:17],ang[31:38]))
        torque = np.concatenate((tor[10:17],tor[31:38]))

    def camera_right_callback(self,msg):
        global cv_image_right
        try:
            bridge = CvBridge()
            cv_image_right = bridge.imgmsg_to_cv2(msg, "bgr8")
            cv_image_right = cv_image_right[0:960, 0:1280]

            if cv_image_right is None:
                rospy.logerr("Failed to capture image from camera.")

        except Exception as err:
            rospy.logerr(f"Error in camera callback: {err}")
    
    def camera_left_callback(self,msg):
        global cv_image_left
        try:
            bridge = CvBridge()
            cv_image_left = bridge.imgmsg_to_cv2(msg, "bgr8")
            cv_image_left = cv_image_left[0:960, 0:1280]

            if cv_image_left is None:
                rospy.logerr("Failed to capture image from camera.")

        except Exception as err:
            rospy.logerr(f"Error in camera callback: {err}")


    def publish_joint_trajectory(self,publisher, joint_names, positions, time_from_start):
        """
        Function for publishing message to move joints

        Parameters
        ----------
        publisher : rospy.Publisher
            publisher
        joint_names : list of string
            list of joint names
        positions : list of float
            list of joint's goal positions(radian)
        time_from_start : float
            transition time from start

        Returns
        -------
        None

        Throws
        ------
        None
        """
        # rospy.loginfo("Publishing joint trajectory")
        # Creates a message.
        trajectory = JointTrajectory()
        trajectory.header.stamp = rospy.Time.now()
        trajectory.joint_names = joint_names
        point = JointTrajectoryPoint()
        point.positions = positions
        point.velocities = [0.0] * len(joint_names)
        point.accelerations = [0.0] * len(joint_names)
        point.effort = [0.0] * len(joint_names)
        point.time_from_start = rospy.Duration(time_from_start)
        trajectory.points.append(point)

        # Publish the message.
        publisher.publish(trajectory)          
        
    # def prediction(self, infer_id):
    #     if infer_id % self.query_frequency == 0:
    #         img_right_t = np.transpose(cv_image_right,(2, 0, 1))
    #         img_left_t = np.transpose(cv_image_left,(2, 0, 1))
    #         _img_t = np.stack([img_right_t,img_left_t], axis=0)
    #         img_t = torch.from_numpy(_img_t / 255.0).float().unsqueeze(0).to(self.device) # (batch(=1), camera_num(=1), channel, height, width)
            
    #         _joint_t = np.concatenate([angle, torque, tactile], axis=0)
    #         # _joint_t = np.concatenate([angle], axis=0)
    #         joint_t = self.pre_process(_joint_t)
    #         joint_t = torch.Tensor(np.expand_dims(joint_t, axis=0)).to(self.device)
            
    #         # prediction
    #         self.all_actions = self.policy(joint_t, img_t)  # [1, query_num, state_dim]
            
    #     if self.config['temporal_agg']:
    #         self.all_time_actions[[infer_id], infer_id: infer_id + self.config['num_queries']] = self.all_actions
    #         actions_for_curr_step = self.all_time_actions[:, infer_id] # [inferloop, statedim]
            
    #         actions_populated = torch.all(actions_for_curr_step != 0, axis=1)
    #         actions_for_curr_step = actions_for_curr_step[actions_populated]
    #         k = 0.01
    #         exp_weights = np.exp(-k * np.arange(len(actions_for_curr_step)))
    #         exp_weights = exp_weights / exp_weights.sum()
    #         exp_weights = torch.from_numpy(exp_weights).to(self.device).unsqueeze(dim=1)
    #         raw_action = (actions_for_curr_step * exp_weights).sum(dim=0, keepdim=True) # [1, statedim]
    #     else:
    #         raw_action = self.all_actions[:, infer_id % self.query_frequency]

    #     # denormalization
    #     raw_action = raw_action.squeeze(0).cpu().detach().numpy()
    #     action = self.post_process(raw_action)
    #     pred_pose = action

    #     return pred_pose
    
    def tensor2numpy(self,x):
        """
        Convert tensor to numpy array.
        """
        if x.device.type == "cpu":
            return x.detach().numpy()
        else:
            return x.cpu().detach().numpy()
            
    def run(self):
        nloop = int(self.control_freq * self.exptime)
        self.inferloop = int(self.inference_freq * self.exptime)
        while cv_image_right is None and cv_image_left is None:
            print("image None")
            rospy.sleep(0.1)

        if self.config['temporal_agg']:
            self.all_time_actions = torch.zeros([self.inferloop, self.inferloop + self.config['num_queries'], self.config['state_dim']]).to(self.device)
            self.action_chunk = torch.zeros([self.inferloop, self.config['num_queries'], self.config['state_dim']]).to(device)
        
        # list of modality value visualization # 
        right_img_list = []
        left_img_list = []
        joint_list = []
        
        input("Are you ready??")
        with torch.inference_mode():
            for loop_ct in range(nloop):
                print("loop_ct:", loop_ct)
                while cv_image_right is None and cv_image_left is None:
                    print("image None")
                    rospy.sleep(0.1)
                img_right_resized_t = cv2.resize(cv_image_right, (320, 240))
                img_left_resized_t = cv2.resize(cv_image_left, (320, 240))
                right_img_list.append(img_right_resized_t)
                left_img_list.append(img_left_resized_t)
                img_right_t = np.transpose(np.array(img_right_resized_t),(2, 0, 1))
                img_left_t = np.transpose(np.array(img_left_resized_t),(2, 0, 1))

                _img_t = np.stack([img_right_t,img_left_t], axis=0)
                img_t = torch.from_numpy(_img_t / 255.0).float().unsqueeze(0).to(self.device) # (batch(=1), camera_num(=1), channel, height, width)
                
                _joint_t = np.concatenate([angle, torque, tactile], axis=0)
                # _joint_t = np.concatenate([angle], axis=0)
                joint_t = self.pre_process(_joint_t)
                joint_t = torch.Tensor(np.expand_dims(joint_t, axis=0)).to(self.device)
                # import ipdb; ipdb.set_trace()
                # prediction
                self.all_actions = self.policy(joint_t, img_t)  # [1, query_num, state_dim]
                loop_ct = min(loop_ct + 1, self.all_time_actions.shape[0] - 1)  # 449以下に制限

                cv2.imwrite(os.path.join(self.right_img_save_dir, f"right_{loop_ct}.png"), cv_image_right)
                cv2.imwrite(os.path.join(self.left_img_save_dir, f"left_{loop_ct}.png"), cv_image_left)
                
                if self.config['temporal_agg']:
                    print("all_time_actions shape:", self.all_time_actions.shape)
                    print("loop_ct:", loop_ct)
                    print("num_queries:", self.config['num_queries'])

                    self.all_time_actions[loop_ct, loop_ct:loop_ct+self.config['num_queries']] = self.all_actions 
                    # all_time_actions.shape = (215, 315, 36)
                    # all_time_actions[loop_ct, loop_ct:loop_ct+num_queries] = [36] 
                    actions_for_curr_step = self.all_time_actions[:, loop_ct]
                    actions_populated = torch.all(actions_for_curr_step != 0, axis=1)
                    actions_for_curr_step = actions_for_curr_step[actions_populated]
                    k = 0.01
                    exp_weights = np.exp(-k * np.arange(len(actions_for_curr_step)))
                    exp_weights = exp_weights / exp_weights.sum()
                    exp_weights = torch.from_numpy(exp_weights).to(device).unsqueeze(dim=1)
                    raw_action = (actions_for_curr_step * exp_weights).sum(dim=0, keepdim=True)
                    
                else:
                    raw_action = self.all_actions[:, loop_ct % self.query_frequency] # (1, 36)
                # denormalization
                raw_action = raw_action.squeeze(0).cpu().detach().numpy()
                action = self.post_process(raw_action)
                pred_pose = action
                joint_list.append(pred_pose)
                filename = os.path.join(self.save_dir, "pred_joint.csv")
                with open(filename, 'a', newline='') as csvfile:
                    writer = csv.writer(csvfile) 
                    if isinstance(pred_pose, torch.Tensor):
                        writer.writerow(pred_pose.detach().numpy())
                    else:   
                        writer.writerow(pred_pose)
                decrease_rate = self.joint_rate/(self.smoothnum-1)
                # import ipdb; ipdb.set_trace()
                # joint_t = self.tensor2numpy(joint_t)
                if loop_ct < self.smoothnum:
                    current_rate = self.joint_rate-decrease_rate*(loop_ct-1)
                    predict_rate = 1-self.joint_rate+decrease_rate*(loop_ct-1)
                    pred_pose =  pred_pose*0.2 + _joint_t*0.8

                if len(pred_pose) > 0:
                    cmd = pred_pose[:14]
                    print("loop_ct:{}, cmd:{}".format(loop_ct, cmd))
                    self.publish_joint_trajectory(
                        publisher = self.pub_pos,
                        joint_names = ['left_arm/joint_1', 'left_arm/joint_2', 'left_arm/joint_3', 'left_arm/joint_4', 'left_arm/joint_5', 'left_arm/joint_6',
                                        'right_arm/joint_1', 'right_arm/joint_2', 'right_arm/joint_3', 'right_arm/joint_4', 'right_arm/joint_5', 'right_arm/joint_6'],
                        positions = [cmd[0], cmd[1], cmd[2], cmd[3], cmd[4], cmd[5],
                                        cmd[7], cmd[8], cmd[9], cmd[10], cmd[11], cmd[12]],
                        time_from_start = 1.0
                    )
                    self.publish_joint_trajectory(
                        publisher = self.pub_imp,
                        joint_names = ['left_arm/joint_7','right_arm/joint_7'],
                        positions = [cmd[6], cmd[13]],
                        time_from_start = 1.0
                    )
                
                    self.r.sleep()
            
        # save result
        right_img = np.array(right_img_list)
        left_img = np.array(left_img_list)
        img = np.stack([right_img, left_img], axis=0)
        target_qpos = np.array(joint_list)
                
        fig, axes = plt.subplots(2, 3, figsize=(12, 8), dpi=60)
        line_colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'cyan', 'magenta', 'yellow', 'black', 'olive', 'lime']
        
        T = len(target_qpos)
        camera_num = len(self.config['camera_names'])
        # アニメーション更新関数
        def anim_update(i):
            for ax in axes.ravel():
                ax.cla()

            # **カメラ画像をプロット**
            # images.shape = (2,215,240,320,3)
            for camera_id in range(camera_num):
                axes[0, camera_id].imshow(img[camera_id, i, :, :, ::-1])
                axes[0, camera_id].axis("off")
                axes[0, camera_id].set_title(self.config['camera_names'][camera_id])
            
            axes[0,1].axis("off")
            axes[0,2].axis("off")
            # **関節角度のプロット**
            axes[1, 0].set_ylim(-2.0, 3.0)
            axes[1, 0].set_xlim(0, T)
            for joint_idx in range(14):
                axes[1, 0].plot(np.arange(i + 1), target_qpos[: i + 1, joint_idx],
                                color=line_colors[joint_idx % len(line_colors)])
            axes[1, 0].set_xlabel("Step")
            axes[1, 0].set_title("Joint Angle")

            # **関節トルクのプロット**
            axes[1, 1].set_ylim(-10.0, 80.0)
            axes[1, 1].set_xlim(0, T)
            for joint_idx in range(14):
                axes[1, 1].plot(np.arange(i + 1), target_qpos[: i + 1, joint_idx + 14], 
                                color=line_colors[joint_idx % len(line_colors)])
            axes[1, 1].set_xlabel("Step")
            axes[1, 1].set_title("Joint Torque")
            
            # **触覚情報のプロット**
            axes[1, 2].set_ylim(0.0, 130.0)
            axes[1, 2].set_xlim(0, T)
            for joint_idx in range(8):
                axes[1, 2].plot(np.arange(i + 1), target_qpos[: i + 1, joint_idx + 28], 
                                color=line_colors[joint_idx % len(line_colors)])
            axes[1, 2].set_xlabel("Step")
            axes[1, 2].set_title("Joint Tactile")
        
        # import ipdb; ipdb.set_trace()        
        tag = os.path.split((os.path.split(args.ckpt_path)[0]))[1]
        epoch = os.path.splitext(os.path.basename(args.ckpt_path))[0]
        plt.suptitle('temporal ensenble: {}, num_queries: {}'.format(self.config['temporal_agg'], self.config['num_queries']))
        ani = anim.FuncAnimation(fig, anim_update, frames=T)
        ani.save(self.save_dir +"/{}_{}.mp4".format(tag, epoch), fps=10, writer="ffmpeg")
        
        print("Finished !!!")
        
if __name__ == "__main__":    
    rospy.init_node('rt_control', anonymous=True, disable_signals=True)
    
    parser = argparse.ArgumentParser(description='Real-time control')
    parser.add_argument('--ckpt_path', type=str, help='path to the checkpoint')
    parser.add_argument('--control_freq', type=int, default=4, help='control frequency') # default 100
    parser.add_argument('--inference_freq', type=int, default=10, help='inference frequency')
    parser.add_argument('--device', type=int, default=0, help='device number')
    args = parser.parse_args()

    if args.device >= 0:
        device = f'cuda:{args.device}'
    else:
        device = 'cpu'

    t = RTControl(args.ckpt_path, args.control_freq, args.inference_freq, device)
    t.run()