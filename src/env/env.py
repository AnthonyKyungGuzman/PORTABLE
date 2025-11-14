import genesis as gs
import math
import torch
import numpy as np
from env.tracer.tracerManager import TracerManager



class ClothTransportEnv:
    def __init__(self, env_cfg, show_viewer=False, eval_mode=False):

        self.env_cfg = env_cfg['sim']
        self.rl_cfg = env_cfg['rl']
        self.entities_cfg = env_cfg['entities']

        gs.init(seed                = self.env_cfg['seed'],
                precision           = self.env_cfg['precision'],
                debug               = self.env_cfg['debug'],
                logging_level       = self.env_cfg['logging_level'],
                backend             = gs.gpu if self.env_cfg['backend'] == "gpu" else gs.cpu,
                logger_verbose_time = self.env_cfg['logger_verbose_time']
            )
                
        self.num_envs = self.rl_cfg['n_env']
        self.num_states = self.rl_cfg['n_states']
        self.num_actions = self.rl_cfg['n_actions']

        self.rl_cfg['n_agents'] = 1 #TODO: REMOVE AFTER DEBUGGING

        self.max_num_agents = self.rl_cfg['n_agents'] #maximum number of agents in one simulation
        self.device = gs.device
        self.rendered_env_num = min(5, self.num_envs)

        self.dt = self.env_cfg['dt']
        self.max_episode_length = math.ceil(self.rl_cfg["episode_length"] / self.dt) # max lenght in step of the simulation

        # create scene
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=self.env_cfg['dt_substeps']),
            viewer_options=gs.options.ViewerOptions(
                max_FPS         = self.env_cfg["max_FPS"],
                res             = (self.env_cfg["cam_res"][0], self.env_cfg["cam_res"][1]),
                camera_pos      = (-80.0, 0.0, 5.0),
                camera_lookat   = (-100.0, 0.0, 1.0),
                camera_fov      = self.env_cfg['cam_fov'],
            ),
            vis_options = gs.options.VisOptions(rendered_envs_idx=list(range(self.rendered_env_num))),
            rigid_options=gs.options.RigidOptions(
                dt=self.dt,
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=True,
                enable_joint_limit=True,
            ),
            show_viewer=show_viewer,
        )

        if eval_mode:
            self._eval_env()
        else:
            self._training_env()

        self._add_scene_entities()
        

        self._add_camera()
        self.scene.build(n_envs=self.num_envs)
        self.cloth_info = {}




        # 

        # self._add_scene_entities()
        # 
        
        # # self._fix_cloth_to_tracers()
          

        # # build scene
        # self.scene.build(n_envs=self.num_envs,env_spacing=(5,5)) #compile_kernels=True
        # # self._get_cloth_closest_particle_to_robot_sphere() #TODO: do this for n environments
        
        self.commands = torch.zeros((self.num_envs, 3), device=gs.device, dtype=gs.tc_float) #3 for xyz

        self.commands[0,:] = torch.tensor([-95,0,0.05])
        self.commands[1,:] = torch.tensor([-95,0,0.05])

        # # # prepare reward functions and multiply reward scales by dt
        # # self.reward_functions, self.episode_sums = dict(), dict()
        # # for name in self.reward_scales.keys():
        # #     self.reward_scales[name] *= self.dt
        # #     self.reward_functions[name] = getattr(self, "_reward_" + name)
        # #     self.episode_sums[name] = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_float)

        # # initialize buffers
        # self.states_buf = torch.zeros((self.num_envs, self.num_states), device=gs.device, dtype=gs.tc_float)
        # self.rew_buf = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_float)
        # self.reset_buf = torch.ones((self.num_envs,), device=gs.device, dtype=gs.tc_int)
        # self.episode_length_buf = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_int)

        # self.actions = torch.zeros((self.num_envs, self.num_actions), device=gs.device, dtype=gs.tc_float)
        # self.last_actions = torch.zeros_like(self.actions)

        # self.i = -1
        # self.max = False


    def step(self):
        linear_vel = -50.0
        angular_vel = 0.0
        # # tracer_wheels_vel=np.array([vel, vel, vel, vel])
        # tracer_wheels_vel=np.array([vel, vel, vel, vel])
        # tracer_wheels_vel= np.vstack((tracer_wheels_vel,-tracer_wheels_vel))
        env_id = np.array([0])   # the velociyt that corresponds to each environment 
       
        for agent in range(self.tracer_mngr.info["num_tracers"]):
            self.tracer_mngr.tracers[agent].agent.control_dofs_velocity(
                    # Minus sign is a hack to achieve forward motion
                    # Probably wheel joint should be rotated to fix this
                    self.tracer_mngr.tracers[agent].calc_wheel_velocities(linear_vel,angular_vel), #TODO: vectorize this so it outputs all the velocities of the agents for all envs
                    dofs_idx_local=self.tracer_mngr.tracers[agent].dofs_idx,
                    envs_idx=env_id
                    
            )
        
        # for agent in range(self.max_num_agents):
        #     sphere_link_id = self.tracers[agent].get_link('sphere_sheet_holder_link')
        #     pos=self.tracers[agent].get_links_pos(links_idx_local=sphere_link_id.idx_local)
        #     self.tracers[agent].control_dofs_velocity(
        #             # Minus sign is a hack to achieve forward motion
        #             # Probably wheel joint should be rotated to fix this
        #             tracer_wheels_vel,
        #             self.tracers_dofs_idx[agent],
        #     )
        #     self.cloth_entity.set_particle_position(self.cloth_info['closest_particle_idx'][agent], torch.tensor(pos.cpu().squeeze().numpy(), device=gs.device, dtype=gs.tc_float),0)
         
        if self.target is not None:
            self.target.set_pos(self.commands, zero_velocity=True)
        self.scene.step()

        if self.entities_cfg['camera']['record']:
            self.camera.render()


    def start_recording(self):
        if self.entities_cfg['camera']['record']:
            self.camera.start_recording()
    
    def stop_recording(self):
        if self.entities_cfg['camera']['record']:
            video_filename = f"{self.env_cfg['log_dir']}/{self.entities_cfg['camera']['filename']}.mp4"
            self.camera.stop_recording(save_to_filename=video_filename, fps=60)



    def _add_scene_entities(self):

        # add plane
        self.scene.add_entity(gs.morphs.Plane())

        # add target
        if self.env_cfg["visualize_target"]:
            
            self.target = self.scene.add_entity(
                morph=gs.morphs.Mesh(
                    file="meshes/sphere.obj",
                    scale=0.1,
                    fixed=False,
                    collision=False,
                    pos=(-95,0,0.5)
                ),
                surface=gs.surfaces.Rough(
                    diffuse_texture=gs.textures.ColorTexture(
                        color=(1.0, 0.5, 0.5),
                    ),
                ),
            )
        else:
            self.target = None

    #     self._add_cloth(display=False)
        self.tracer_mngr = TracerManager(self.scene, num_tracers=1)
        
          

    def _add_camera(self):
        self.camera = self.scene.add_camera(res    = (1280, 960),
                                            pos    = (-15.5, 20, 3),
                                            lookat = (0, 0, 0.5),
                                            fov    = 30,
                                            GUI    = self.entities_cfg['camera']['render']
                                        )


    # def _get_cloth_closest_particle_to_robot_sphere(self):
    #     self.cloth_info['closest_particle_idx'] = []
    #     for agent in range(self.max_num_agents):
    #         sphere_link_id = self.tracers[agent].get_link('sphere_sheet_holder_link')
    #         pos=self.tracers[agent].get_links_pos(links_idx_local=sphere_link_id.idx_local)
    #         self.cloth_info['closest_particle_idx'].append(self.cloth_entity.find_closest_particle(pos.cpu().squeeze().squeeze().tolist()))


    # def _add_cloth(self, display=True):
    #     self.cloth_info = {}
        
    #     self.cloth_info['dim'] = torch.tensor([0.5, 0.5], device=gs.device, dtype=gs.tc_float) #x,y TODO: get this dimension in an automated manner
    #     self.cloth_info['scale'] = float(self.entities_cfg['cloth']['scale'][0] + (self.entities_cfg['cloth']['scale'][1] - self.entities_cfg['cloth']['scale'][0]) * torch.rand(self.entities_cfg['cloth']['n_cloths']))
    #     self.cloth_info['rho'] = float(self.entities_cfg['cloth']['rho'] * torch.rand(self.entities_cfg['cloth']['n_cloths']))
    #     self.cloth_info['scaled_dim'] = self.cloth_info['dim']*self.cloth_info['scale']
        
    #     if display:
    #         self.cloth_entity = self.scene.add_entity(material=gs.materials.PBD.Cloth(rho=self.cloth_info['rho']),
    #                                                     morph=gs.morphs.Mesh(
    #                                                         file='meshes/cloth.obj',
    #                                                         scale=self.cloth_info['scale'],
    #                                                         pos=(0, 0, 1.2675), 
    #                                                         euler=(0.0, 0, 0.0),
    #                                                     ),
    #                                                     surface=gs.surfaces.Default(
    #                                                             color=(0.1725, 0.3725, 0.2039, 1.0),
    #                                                             vis_mode='visual',
    #                                                             )
    #                                                     )
    def get_env_entities_info(self):
        self.entities_info = {}
        self.entities_info["cloth"] = self.cloth_info
        self.entities_info["tracer_manager"] = {}
        self.entities_info["tracer_manager"]["info"] = self.tracer_mngr.info
        for i in range(self.tracer_mngr.info["num_tracers"]):
            tracer_str = "tracer_"+str(i)
            self.entities_info["tracer_manager"][tracer_str] = self.tracer_mngr.tracers[i].info
        return self.entities_info

    # # def _fix_cloth_to_tracers(self):
    # #     cloth_1.fix_particle(cloth_1.find_closest_particle((-1, -1, 1.0)), 0)
    # #     rigid        = self.scene.sim.rigid_solver          # low-level rigid body solver
    # #     tracer1_sphere = self.tracers[0].get_links_pos("sphere_sheet_holder_link")        # 
    # #     cube_link    = self.cloth_entity.get_link("box_baselink")   # the link we want to pick

    # #     ################ Reach pre-grasp pose ################
    # #     q_pregrasp = franka.inverse_kinematics(
    # #         link = end_effector,
    # #         pos  = np.array([0.65, 0.0, 0.13]),  # just above the cube
    # #         quat = np.array([0, 1, 0, 0]),        # down-facing orientation
    # #     )
    # #     franka.control_dofs_position(q_pregrasp[:-2], np.arange(7))  # arm joints only
    # #     for _ in range(50):
    # #         scene.step()

    # #     ################ Attach (activate suction) ################
    # #     link_cube   = np.array([cube_link.idx],   dtype=gs.np_int)
    # #     link_franka = np.array([end_effector.idx], dtype=gs.np_int)
    # #     rigid.add_weld_constraint(link_cube, link_franka)

    #     # self.scene.link_entities(parent_entity=self.cloth_entity, child_entity=self.tracers[0])
    #     # self.scene.link_entities(parent_entity=self.cloth_entity, child_entity=self.tracers[1])
    #     # self.scene.link_entities(parent_entity=self.cloth_entity, child_entity=self.tracers[2])
    #     # self.scene.link_entities(parent_entity=self.cloth_entity, child_entity=self.tracers[3])
        



    # #TODO: Store variables in file for paper
    # #def store_variables
    # # self.cloth_info


   


    def _eval_env(self):
        pass



    def _training_env(self):
        box_size=(200,2,5)
        self.scene.add_entity(
            morph=gs.morphs.Box(pos=(0,100,5),
                                size=box_size),
        )
        self.scene.add_entity(
            morph=gs.morphs.Box(pos=(0,-100,5),
                                size=box_size),
        )
        self.scene.add_entity(
            morph=gs.morphs.Box(pos=(101,0,5),
                                size=box_size,
                                euler=(0,0,90)),
        )
        self.scene.add_entity(
            morph=gs.morphs.Box(pos=(-101,0,5),
                                size=box_size,
                                euler=(0,0,90)),
        )

        
        
        # self._add_cloth()
        # self._add_camera()
        # pass


    



# cloth_1.fix_particle(cloth_1.find_closest_particle((-1, -1, 1.0)), 0)
# cloth_1.fix_particle(cloth_1.find_closest_particle((1, 1, 1.0)), 0)
# cloth_1.fix_particle(cloth_1.find_closest_particle((-1, 1, 1.0)), 0)
# cloth_1.fix_particle(cloth_1.find_closest_particle((1, -1, 1.0)), 0)

# # cloth_2.fix_particle(cloth_2.find_closest_particle((-1, -1, 1.0)), 0)

# horizon = 1000
# for i in range(horizon):
#     scene.step()








