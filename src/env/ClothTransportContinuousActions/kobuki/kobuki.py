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



class KobukiController(KobukiBase):

    def __init__(self, robot_id, offset_formation, k_p=1.5, k_obs=2.0, d_min=0.5):
        self.id = robot_id
        self.offset = offset_formation # relative position in formation
        self.k_p = k_p     
        self.k_obs = k_obs  
        self.d_min = d_min  # safe_distance
        
        self.max_v = self.MAX_LINEAR_VEL  # m/s
        self.max_w = self.MAX_ANGULAR_VEL # rad/s

    def compute_control(self, state, target_pose, obstacles):
        """
        Calcula las velocidades lineal (v) y angular (w).
        state: [x, y, theta]
        target_pose: [x, y] del líder o punto de trayectoria
        obstacles: Lista de [x, y] de obstáculos cercanos
        """
        x, y, theta = state
        
        # 1. Vector de Seguimiento y Formación
        # El objetivo real es la posición del líder más el desfase de formación
        desired_pos = target_pose + self.offset
        error_pos = desired_pos - np.array([x, y])
        
        v_attr = self.k_p * error_pos

        # 2. Vector de Evitación de Obstáculos (Repulsión)
        v_rep = np.array([0.0, 0.0])
        for obs in obstacles:
            dist_vec = np.array([x, y]) - np.array(obs)
            dist = np.linalg.norm(dist_vec)
            if dist < self.d_min:
                # Fuerza inversamente proporcional al cuadrado de la distancia
                v_rep += self.k_obs * (1.0/dist - 1.0/self.d_min) * (dist_vec / dist**3)

        # 3. Vector Resultante
        v_total = v_attr + v_rep
        
        # 4. Transformación a Coordenadas del Robot (Uniciclo)
        v_linear = np.linalg.norm(v_total)
        target_angle = np.arctan2(v_total[1], v_total[0])
        
        # Error de orientación
        angle_err = self.normalize_angle(target_angle - theta)
        v_angular = 2.0 * angle_err # Ganancia proporcional de giro

        return self.saturate_velocities(v_linear, v_angular)

    @staticmethod
    def normalize_angle(angle):
        return (angle + np.pi) % (2 * np.pi) - np.pi

    def saturate_velocities(self, v, w):
        v = np.clip(v, -self.max_v, self.max_v)
        w = np.clip(w, -self.max_w, self.max_w)
        return v, w

    


        