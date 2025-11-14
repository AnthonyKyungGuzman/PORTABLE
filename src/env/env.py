import genesis as gs
import math
import torch
import numpy as np
from env.tracerManager import TracerManager
from env.clothManager import ClothManager



class ClothTransportEnv:
    def __init__(self, env_cfg, logger, show_viewer=False, eval_mode=False):

        self.env_cfg = env_cfg['sim']
        self.rl_cfg = env_cfg['rl']
        self.entities_cfg = env_cfg['entities']
        self.logger = logger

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
                camera_pos      = self.env_cfg['cam_pos'],
                camera_lookat   = self.env_cfg['cam_lookat'],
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
        
        # # self._fix_cloth_to_tracers()
          

        # # build scene
        # self.scene.build(n_envs=self.num_envs,env_spacing=(5,5)) #compile_kernels=True
        # # self._get_cloth_closest_particle_to_robot_sphere() #TODO: do this for n environments
        
        self.commands = torch.zeros((self.num_envs, 3), device=gs.device, dtype=gs.tc_float) #3 for xyz

        for i in range(self.num_envs):
            self.commands[i,:] = torch.tensor([-95,0,0.05]) #TODO: Change to determine random target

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
        
        self.cloth.get_cloth_closest_particle_to_robot_sphere(self.tracer_mngr)

        load_env_time = 1/self.dt
        for i in range(int(load_env_time)):
            for agent_idx in range(self.tracer_mngr.info["num_tracers"]):
                self.cloth.update_position(self.tracer_mngr.tracers[agent_idx].agent, agent_idx)
            if self.target is not None:
                self.target.set_pos(self.commands, zero_velocity=True)
            self.scene.step()


    def step(self):
        linear_vel = -50.0
        angular_vel = 0.0
        # # tracer_wheels_vel=np.array([vel, vel, vel, vel])
        # tracer_wheels_vel=np.array([vel, vel, vel, vel])
        # tracer_wheels_vel= np.vstack((tracer_wheels_vel,-tracer_wheels_vel))
        env_id = np.array([0])   # the velociyt that corresponds to each environment 
       
        for agent_idx in range(self.tracer_mngr.info["num_tracers"]):
            self.tracer_mngr.tracers[agent_idx].agent.control_dofs_velocity(
                    # Minus sign is a hack to achieve forward motion
                    # Probably wheel joint should be rotated to fix this
                    self.tracer_mngr.tracers[agent_idx].calc_wheel_velocities(linear_vel,angular_vel), #TODO: vectorize this so it outputs all the velocities of the agents for all envs
                    dofs_idx_local=self.tracer_mngr.tracers[agent_idx].dofs_idx,
                    envs_idx=env_id
            )
            self.cloth.update_position(self.tracer_mngr.tracers[agent_idx].agent, agent_idx)
        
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
            for i in range(len(self.entities_cfg['camera']['pos'])):
                self.camera[i].render()


    def start_recording(self):
        if self.entities_cfg['camera']['record']:
            for i in range(len(self.entities_cfg['camera']['pos'])):
                self.camera[i].start_recording()
    
    def stop_recording(self):
        if self.entities_cfg['camera']['record']:
            for i in range(len(self.entities_cfg['camera']['pos'])):
                video_filename = f"{self.env_cfg['log_dir']}/{self.entities_cfg['camera']['filename']+str(i)}.mp4"
                self.camera[i].stop_recording(save_to_filename=video_filename, fps=60)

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

        self.cloth = ClothManager(self.scene,self.entities_cfg, position=(0,0)) #TODO: change to be random position in x and y
        self.tracer_mngr = TracerManager(self.scene, self.cloth.info, self.logger, num_tracers=self.rl_cfg['n_agents']) #add rovers self.max_num_agents

        
    def _add_camera(self):
        self.camera = []
        for i in range(len(self.entities_cfg['camera']['pos'])):
            self.camera.append(self.scene.add_camera(res    = (1280, 960),
                                                pos    = self.entities_cfg['camera']['pos'][i],
                                                lookat = self.entities_cfg['camera']['lookat'][i],
                                                fov    = 30,
                                                GUI    = self.entities_cfg['camera']['render']
                                            )
                               )
            
    # def _get_cloth_closest_particle_to_robot_sphere(self):
    #     self.cloth_info['closest_particle_idx'] = []
    #     for agent in range(self.max_num_agents):
    #         sphere_link_id = self.tracers[agent].get_link('sphere_sheet_holder_link')
    #         pos=self.tracers[agent].get_links_pos(links_idx_local=sphere_link_id.idx_local)
    #         self.cloth_info['closest_particle_idx'].append(self.cloth_entity.find_closest_particle(pos.cpu().squeeze().squeeze().tolist()))

            
    def get_env_entities_info(self):
        self.entities_info = {}
        self.entities_info["cloth"] = self.cloth.info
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



    



# cloth_1.fix_particle(cloth_1.find_closest_particle((-1, -1, 1.0)), 0)
# cloth_1.fix_particle(cloth_1.find_closest_particle((1, 1, 1.0)), 0)
# cloth_1.fix_particle(cloth_1.find_closest_particle((-1, 1, 1.0)), 0)
# cloth_1.fix_particle(cloth_1.find_closest_particle((1, -1, 1.0)), 0)

# # cloth_2.fix_particle(cloth_2.find_closest_particle((-1, -1, 1.0)), 0)

# horizon = 1000
# for i in range(horizon):
#     scene.step()








