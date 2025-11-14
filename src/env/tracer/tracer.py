import genesis as gs
import numpy as np




class Tracer():
    def __init__(self, scene, position=(0.0,0.0)):
        self.z_starting_value = 0.15 #distance above the ground so it does not get stuck
        self.wheel_distance = 0.4074832
        # self.joint_names = ['left_wheel',  'right_wheel', 'fl_castor_wheel', 'fr_castor_wheel', 'rr_castor_wheel', 'rl_castor_wheel', 'fl_wheel', 'fr_wheel', 'rr_wheel', 'rl_wheel']
        self.joint_names = ['fl_wheel',
                            'rl_wheel',
                            'fr_wheel',
                            'rr_wheel'
                            ]        
        self.dofs_idx = []
        self.info={}
        self.setup(scene, position)

    def setup(self, scene, position):   
        position= np.array(list(position) + [self.z_starting_value])
        self.info["start_position"] = position
        self.agent = scene.add_entity(gs.morphs.URDF(file="env/tracer/urdf/tracer_w0_dae_4_wheels.urdf",
                                                     links_to_keep=['sphere_sheet_holder_link'],
                                                     pos   = position,
                                                     euler = (0, 0, 0),
                                                     decompose_robot_error_threshold=0.4,
                                                     decimate_aggressiveness=2,)
                                     )
        self.dofs_idx = [self.agent.get_joint(name).dof_idx_local for name in self.joint_names]


    def calc_wheel_velocities(self,linear_vel, angular_vel):
        right_vel = linear_vel + (angular_vel*self.wheel_distance)/2
        left_vel =  linear_vel - (angular_vel*self.wheel_distance)/2
        return [left_vel]*2 + [right_vel]*2

        