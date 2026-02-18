import genesis as gs
import numpy as np
import torch
from itertools import product

import torch.nn.functional as F

from types import SimpleNamespace as SN

kobuki_urdf_files = {
    "standard": "env/ClothTransportContinuousActions/kobuki/urdf/kobuki.urdf",
    "no_dae": "env/ClothTransportContinuousActions/kobuki/urdf/kobuki_wo_dae.urdf",
    "no_dae_no_sensors": "env/ClothTransportContinuousActions/kobuki/urdf/kobuki_wo_dae_wo_sensors_joints.urdf" # kobuki_wo_dae_wo_sensors_joints_wo_base_footprint.urdf" #/
    }

class KobukiBase():
    #TODO: get data from URDF file
    LENGHT = 0.10938 
    RADIUS = 0.178
    WHEEL_RADIUS = 0.035
    TRACK_WIDTH = 0.23 # Distance between wheels
    DIM = [RADIUS, RADIUS, LENGHT] #x,y,z dimensions 
    JOINT_NAMES = ['wheel_right_joint', 'wheel_left_joint'] #TODO: get joint names from URDF
    OBSTACLE_KEEP_OUT_RADIUS = 1 #radius in which the obstacles cannot be near the kobuki
    MIN_TARGET_PROXIMITY = 1 + RADIUS #minimum distance from target to kobuki
    Z_INITIAL_VALUE = 0  #distance above the ground so it does not get stuck (URDF already takes care of this init value)

    LINEAR_VEL_DISCRETE_ACTIONS = [0.0, 0.5, 1.0]  # m/s
    ANGULAR_VEL_DISCRETE_ACTIONS = [-1.0, -0.5, 0.0, 0.5, 1.0]  # rad/s

    DISCRETE_ACTIONS = list(product(LINEAR_VEL_DISCRETE_ACTIONS, ANGULAR_VEL_DISCRETE_ACTIONS)) 
    DISCRETE_ACTIONS_TORCH = torch.tensor(DISCRETE_ACTIONS)

    @classmethod
    def get_wheel_velocities(self, vel):
        v_linear, v_angular = vel[:,:,0], vel[:,:,1]

        v_left = v_linear - (v_angular * self.TRACK_WIDTH / 2.0)
        v_right = v_linear + (v_angular * self.TRACK_WIDTH / 2.0)
        
        left_rad_s = v_left / self.WHEEL_RADIUS
        right_rad_s = v_right / self.WHEEL_RADIUS
        
        return torch.stack([right_rad_s, left_rad_s], dim=-1)
    
    @classmethod
    def get_discrete_actions(self, actions):
        
        discrete_actions_torch = self.DISCRETE_ACTIONS_TORCH.to(actions.device)
        return discrete_actions_torch[torch.argmax(actions, dim=1)]      
        
        # return torch.tensor(self.DISCRETE_ACTIONS, device=actions.device)
        # linear_vel = torch.tensor(self.LINEAR_VEL_DISCRETE_ACTIONS, device=actions.device)[torch.argmax(actions[:, :len(self.LINEAR_VEL_DISCRETE_ACTIONS)], dim=1)]
        # angular_vel = torch.tensor(self.ANGULAR_VEL_DISCRETE_ACTIONS, device=actions.device)[torch.argmax(actions[:, len(self.LINEAR_VEL_DISCRETE_ACTIONS):], dim=1)]
        # return torch.stack([linear_vel, angular_vel], dim=-1)

    @classmethod
    def map_tanh_to_discrete_action(self, actions):
        '''
        Maps continuous actions in range [-1, 1] to discrete actions defined in DISCRETE_ACTIONS
        '''
        actions = torch.clamp(actions, -1.0, 1.0)
        discrete_actions = (actions[:,0] + 1) / 2 * (14 - 0) + 0
        discrete_actions = torch.round(discrete_actions).long()
        discrete_actions = F.one_hot(discrete_actions, 15).float()
        
        return discrete_actions #torch.tensor(discrete_actions, device=actions.device)
    
    @classmethod
    def normalize_action_range(cls, actions):
        '''
        Maps continuous actions in range [-1, 1] to [0, 1] for linear velocity
        and keeps angular velocity in range [-1, 1]
        '''   
        actions[:, 0] = (actions[:,0] + 1) / 2
        actions[:, 0] = torch.clamp(actions[:,0], 0.0, 1.0)

        # actions[:, 1] = torch.clamp(actions[:,1], -0.5, 0.5)
        return actions





class Kobuki(KobukiBase):

    def __init__(self, scene, position=(0.0, 0.0, KobukiBase.Z_INITIAL_VALUE)):
        self.info = SN()
        self.position = position
        self.agent = scene.add_entity(gs.morphs.URDF(file=kobuki_urdf_files['no_dae_no_sensors'],
                                                     links_to_keep=['sphere_sheet_holder_link'],
                                                     pos   = position,
                                                     euler = (0, 0, 0),
                                                     decompose_robot_error_threshold=0.4,
                                                     decimate_aggressiveness=2,)
                                     )
        self.dofs_idx = [self.agent.get_joint(name).dof_idx_local for name in self.JOINT_NAMES]

    


        