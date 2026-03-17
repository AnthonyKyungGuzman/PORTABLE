import genesis as gs
import numpy as np
import torch
from itertools import product

import torch.nn.functional as F

from types import SimpleNamespace as SN

kobuki_urdf_files = {
    "standard": "env/ClothTransportContinuousActionsTest/kobuki/urdf/kobuki.urdf",
    "no_dae": "env/ClothTransportContinuousActionsTest/kobuki/urdf/kobuki_wo_dae.urdf",
    "no_dae_no_sensors": "env/ClothTransportContinuousActionsTest/kobuki/urdf/kobuki_wo_dae_wo_sensors_joints.urdf", # kobuki_wo_dae_wo_sensors_joints_wo_base_footprint.urdf" #/
    "no_dae_no_sensors_rl": "env/ClothTransportContinuousActionsTest/kobuki/urdf/kobuki_wo_dae_wo_sensors_joints_rl.urdf",
    "no_dae_no_sensors_leader": "env/ClothTransportContinuousActionsTest/kobuki/urdf/kobuki_wo_dae_wo_sensors_joints_leader.urdf"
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

    MAX_LINEAR_VEL = 1.0     # m/s
    MAX_ANGULAR_VEL = 1.0    # rad/s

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
    def normalize_action_range(self, actions):
        '''
        Maps continuous actions in range [-1, 1] to [0, 1] for linear velocity
        and keeps angular velocity in range [-1, 1]
        '''   
        actions[:, 0] = (actions[:,0] + 1) / 2
        actions[:, 0] = torch.clamp(actions[:,0], 0.0, self.MAX_LINEAR_VEL)

        # actions[:, 1] = torch.clamp(actions[:,1], -0.5, 0.5)
        return actions




class Kobuki(KobukiBase):

    def __init__(self, scene, position=(0.0, 0.0, KobukiBase.Z_INITIAL_VALUE), type='standard'):
        self.info = SN()
        self.position = position
        kobiki_URDF =  None
        match type:
            case 'rl':
                kobiki_URDF = kobuki_urdf_files['no_dae_no_sensors_rl']
            case 'leader':
                kobiki_URDF = kobuki_urdf_files['no_dae_no_sensors_leader']  
            case 'standard'| _:  
                kobiki_URDF =  kobuki_urdf_files['no_dae_no_sensors']   
   
        self.agent = scene.add_entity(gs.morphs.URDF(file=kobiki_URDF,
                                                     links_to_keep=['sphere_sheet_holder_link'],
                                                     pos   = position,
                                                     euler = (0, 0, 0),
                                                     decompose_robot_error_threshold=0.4,
                                                     decimate_aggressiveness=2,)
                                     )
        self.dofs_idx = [self.agent.get_joint(name).dof_idx_local for name in self.JOINT_NAMES]


class KobukiController(KobukiBase):
    """
    Gestor de Control Vectorizado para una flota de robots Kobuki.
    Implementa seguimiento de trayectoria, formación rotacional y 
    evasión de obstáculos en un solo paso de cómputo.
    """
    def __init__(self, num_env, num_robots, offsets, params):
        self.num_env = num_env
        self.N = num_robots
        self.k_p_pos = params.k_p_pos
        self.k_p_angular = params.k_p_angular 
        self.k_p_obs = params.k_p_obs
        self.k_p_goal = params.k_p_goal
        self.obs_d_min = params.obs_d_min
        self.obs_radius = params.obs_radius
        self.epsilon = params.epsilon
        self.leader_id = params.leader_id[0] # this is a list, could have more than one leader
        
        # (E N,2) [dx, dy]
        self.offsets = offsets  #
        
        self.limit_v = self.MAX_LINEAR_VEL   # m/s
        self.limit_w = self.MAX_ANGULAR_VEL  # rad/s
    
    def update_offsets(self, offsets):
        self.offsets = offsets

    def step(self, states, global_goals, obstacles):
        """
        One step for all robots
        states: torch.tensor de forma (E, N, 3) -> [x, y, theta] per robot
        leader_pose: torch.tensor (E, 3) -> [x_L, y_L, theta_L]
        obstacles: torch.tensor (M, 2) -> [x, y] of M obstacels
        """
        pos = states[:, :, :2]    # (E, N, 2)
        theta = states[:, :, 2]   # (E, N)

        leader_pos = pos[:, self.leader_id, :] # (E, 2)
        leader_theta = theta[:, self.leader_id] # (E)

        error_goal = global_goals - leader_pos
        dist_goal = torch.norm(error_goal, dim=1, keepdim=True)
        v_goal_dir = error_goal / (dist_goal + 1e-6)
        
        # Rotate offsets according to leader, so the formation rotates along with it
        cos_l = torch.cos(leader_theta)
        sin_l = torch.sin(leader_theta)

        R = torch.stack([ torch.stack([cos_l, -sin_l], dim=-1), # (E, 2, 2)
                          torch.stack([sin_l, cos_l], dim=-1)
                        ], dim=1)
        
        # Rotated offsets: (E, N, 2) @ (E, 2, 2) -> (E, N, 2)
        rotated_offsets = torch.bmm(self.offsets, R.transpose(1, 2))
        target_positions = leader_pos.unsqueeze(1) + rotated_offsets

        # Attraction Component (Formation Error)
        v_attr = self.k_p_pos * (target_positions - pos)
        # Apply velocity to reach the goal to the leader        
        v_attr[:, self.leader_id, :] += self.k_p_goal * v_goal_dir 

        # Repulsive component (Evade Obstacles)
        v_rep = torch.zeros_like(v_attr)
        if obstacles.numel() > 0:
            diff = pos.unsqueeze(2) - obstacles.unsqueeze(1) # (E, N, M, 2)
            dist = torch.norm(diff, dim=-1, keepdim=True) - self.RADIUS - self.obs_radius   # (E, N, M, 1)
            
            mask = (dist < self.obs_d_min) & (dist > self.epsilon)
            rep_scale = self.k_p_obs * (1.0/dist - 1.0/self.obs_d_min) * (1.0/(dist**2))
            v_rep = torch.sum(mask * rep_scale * diff, dim=2)   # Sum the effect of all obstacles

            unit_rep = diff / (dist + 1e-6)

            # 2. Creamos el vector tangencial (rotación de 90 grados)
            # Si unit_rep es [dx, dy], el tangencial es [-dy, dx]
            v_tangential = torch.stack([-unit_rep[..., 1], unit_rep[..., 0]], dim=-1)

            # 3. Definimos una ganancia tangencial (k_tan)
            k_tan = 0.5 * self.k_p_obs # Ajusta según la agresividad del giro deseada

            # 4. Sumamos ambas fuerzas: Repulsión pura + Desvío lateral
            v_rep_total = (mask * rep_scale * unit_rep) + (mask * rep_scale * k_tan * v_tangential)

            v_rep = torch.sum(v_rep_total, dim=2) # Sumar sobre todos los obstáculos (M)
        
        # Fuse attraction and repulsive behaviors and convert to unicicle
        v_total = v_attr + v_rep
        
        # Lineal velocity : Projection of v_total over robots axis
        v_linear = torch.norm(v_total, dim=-1)
        target_theta = torch.atan2(v_total[:, :, 1], v_total[:, :, 0])
        
        # Angular velocity: Orientation to the resultant vector
        angle_err = target_theta - theta
        angle_err = torch.atan2(torch.sin(angle_err), torch.cos(angle_err))
        v_angular = self.k_p_angular* angle_err

        v_out = torch.clip(v_linear, -self.limit_v, self.limit_v)
        w_out = torch.clip(v_angular, -self.limit_w, self.limit_w)

        return torch.stack([v_out, w_out], dim=-1) 
