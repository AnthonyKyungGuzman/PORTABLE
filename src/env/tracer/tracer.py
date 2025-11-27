import genesis as gs
import numpy as np




class Tracer():
    z_starting_value = 0.15 #distance above the ground so it does not get stuck
    wheel_distance = 0.4074832
    dim = [0.6200000, 0.585000, 0.235000] #TODO: get dimension from URDF file
    radius = 0.32 #Radius of the tracer to detect collisions
    radius_target = 1 + radius #radius in which the target cannot be near the tracers
    radius_obstacle = 1.5 + radius #radius in which the obstacles cannot be near the tracers
    # joint_names = ['left_wheel',  'right_wheel', 'fl_castor_wheel', 'fr_castor_wheel', 'rr_castor_wheel', 'rl_castor_wheel', 'fl_wheel', 'fr_wheel', 'rr_wheel', 'rl_wheel']
    joint_names = ['fl_wheel', 'rl_wheel', 'fr_wheel', 'rr_wheel'] #TODO: get joint names from URDF
    WHEEL_FACTOR = wheel_distance / 2

    def __init__(self, scene, position=(0.0, 0.0, z_starting_value), obstacle_radius=radius_obstacle):
        self.info={}
        # position= np.array(list(position) + [self.z_starting_value])
        self.info["position"] = position
        self.agent = scene.add_entity(gs.morphs.URDF(file="env/tracer/urdf/tracer_w0_dae_4_wheels.urdf",
                                                     links_to_keep=['sphere_sheet_holder_link'],
                                                     pos   = position,
                                                     euler = (0, 0, 0),
                                                     decompose_robot_error_threshold=0.4,
                                                     decimate_aggressiveness=2,)
                                     )
        self.dofs_idx = [self.agent.get_joint(name).dof_idx_local for name in self.joint_names]
        self.radius_obstacle = obstacle_radius


    def calc_wheel_velocities(self,linear_vel, angular_vel):
        right_vel = linear_vel + (angular_vel*self.WHEEL_FACTOR)
        left_vel =  linear_vel - (angular_vel*self.WHEEL_FACTOR)
        
        return np.array([left_vel]*2 + [right_vel]*2)

        