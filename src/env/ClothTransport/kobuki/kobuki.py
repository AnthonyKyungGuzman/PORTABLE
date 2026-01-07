import genesis as gs
import numpy as np
import torch

from types import SimpleNamespace as SN

kobuki_urdf_files = {
    "standard": "env/ClothTransport/kobuki/urdf/kobuki.urdf",
    "no_dae": "env/ClothTransport/kobuki/urdf/kobuki_wo_dae.urdf",
    "no_dae_no_sensors": "env/ClothTransport/kobuki/urdf/kobuki_wo_dae_wo_sensors_joints.urdf"
    }

class KobukiBase():
    #TODO: get data from URDF file
    LENGHT=0.10938 
    RADIUS=0.178
    WHEEL_RADIUS=0.035
    TRACK_WIDTH=0.23 # Distance between wheels
    DIM = [RADIUS, RADIUS, LENGHT] #x,y,z dimensions 
    JOINT_NAMES = ['wheel_right_joint', 'wheel_left_joint'] #TODO: get joint names from URDF
    OBSTACLE_KEEP_OUT_RADIUS = 1 #radius in which the obstacles cannot be near the kobuki
    MIN_TARGET_PROXIMITY = 1 + RADIUS #minimum distance from target to kobuki
    # z_starting_value = 0.15 #distance above the ground so it does not get stuck
    

    def get_wheel_velocities(self, vel):
        v_linear, v_angular = vel[:,:,0], vel[:,:,1]

        v_left = v_linear - (v_angular * self.TRACK_WIDTH / 2.0)
        v_right = v_linear + (v_angular * self.TRACK_WIDTH / 2.0)
        
        left_rad_s = v_left / self.WHEEL_RADIUS
        right_rad_s = v_right / self.WHEEL_RADIUS
        
        return torch.stack([right_rad_s, left_rad_s], dim=-1)


class Kobuki(KobukiBase):

    def __init__(self, scene, position=(0.0, 0.0, 0.0)):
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

    


        