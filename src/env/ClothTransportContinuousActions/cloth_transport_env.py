import genesis as gs
import math
import torch
import numpy as np

from types import SimpleNamespace as SN

from env.gs_base_env import GS_BaseEnv
from env.ClothTransportContinuousActions.rover_manager import RoverManager, ROVER, ROVER_BASE
from env.ClothTransportContinuousActions.cloth_manager import ClothManager
from lib.trackers import TrajectoryRecorder
from lib.constants import WARNING_STR

from lib.registry import ENVS_REGISTRY

import time

@ENVS_REGISTRY.register("ClothTransportContinuousActionsEnv")
class ClothTransportEnv(GS_BaseEnv):
    GOAL_RADIUS=0.1 #in cm
    MIN_DISTANCE_BETWEEN_GOAL_AND_OBSTACLE = 1.0  # distance to be apart from obstacle
    MIN_DISTANCE_BETWEEN_OBSTACLES = 0.3 #in meters
    OBSTACLE_HEIGHT = 1.5
    OBSTACLE_Z_INIT_VALUE = OBSTACLE_HEIGHT/2 #if obstacles not initialized at minimum this height objects bounce and go away
    MIN_OBSTACLE_RADIUS = 0.2 
    MAX_OBSTACLE_RADIUS = 0.2 #0.4
    MAX_OBSTACLES_ALIGNED = 3 # amount of obstacles that can be aligned to determine the obstacle area
    COLLISION_THRESHOLD = 0.007 # distance between geometries to consider a collision, in meters. This is used when not using the collision detection implemented in Genesis, which is less accurate but faster. If using the collision detection implemented in Genesis, this threshold is not used and the collision is determined by the contact points between geometries.
    GOAL_EXTRA_BOUNDARY = 1.5 # extra boundary around the goal sampling area to ensure that the goal is not sampled too close to the obstacles that are on the boundaries of the environment, in meters

    def __init__(self, params, mode, logger):
        super().__init__(params, mode, logger)
        # configure mode function called in base init

        self.rendered_env_num = min(5, self.num_envs)
        self.dt = self.env_cfg.dt
        
        # create scene
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=self.env_cfg.dt_substeps),
            viewer_options=gs.options.ViewerOptions(
                max_FPS         = self.env_cfg.max_FPS,
                res             = (self.env_cfg.cam_res[0], self.env_cfg.cam_res[1]),
                camera_pos      = self.env_cfg.cam_pos,
                camera_lookat   = self.env_cfg.cam_lookat,
                camera_fov      = self.env_cfg.cam_fov,
            ),
            vis_options = gs.options.VisOptions(rendered_envs_idx=list(range(self.rendered_env_num))),
            rigid_options=gs.options.RigidOptions(
                dt=self.dt,
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=True,
                enable_self_collision=False,
                enable_joint_limit=True,
                # use_gjk_collision=True

            ),
            show_viewer= self.env_cfg.show_viewer,
        )
        
        self.camera = None
        self._add_camera()
        self._add_scene_entities()

        self.num_agents = self.rover_mngr.get_rovers_num() # get number of rovers, they might have changed when creating the rover manager due to the cloth size
        self.num_non_rl_agents  =  self.num_agents - self.num_rl_agents
        self.rover_mngr.update_non_rl_num_agents(self.num_non_rl_agents) # update the number of non rl agents in the rover manager, which is needed to properly initialize the rover controller when using non rl agents and to step the non rl agents in the step_non_rl function

        self._calculate_env_bounds() # calculate the environment bounds based on the cloth size and the env_bounds_ratio parameter, which is a multiplier of the cloth size to determine the size of the environment. This way we can have a dynamic environment size based on the cloth size, which can be useful when changing the cloth size for different experiments. The env_bounds are given in the format [x_min, x_max, y_min, y_max].
        self._set_env_info()


        if self.mode == 'eval':
            self.trajectory_recorder = TrajectoryRecorder(num_rovers=self.num_agents,
                                                          logger=self.logger,
                                                          record_dims=2, 
                                                          save_path=self.log_path)
            
        self.target_pos = torch.zeros((self.num_envs, 3), device=gs.device, dtype=gs.tc_float).contiguous()
        self.GOAL_RADII = torch.full((self.num_envs,1),self.GOAL_RADIUS,device=gs.device,dtype=gs.tc_float)

        self.curriculum_learning_update(init=True)
        self._resample_target(torch.arange(self.num_envs,device=gs.device))
        self._resample_obstacles(torch.arange(self.num_envs,device=gs.device), init=True)     

        self._add_obstacle_entities()

        if self.num_non_rl_agents > 0:
            self.rover_mngr.init_rovers_ctrl()
        
        self.scene.build(n_envs=self.num_envs) #env_spacing=(5,5)

        # #Debug lines to see different environment areas
        # self.scene.draw_debug_line(torch.tensor([self.env_bounds[0],self.env_bounds[0],1],device=self.device), torch.tensor([self.env_bounds[0],self.env_bounds[1],1],device=self.device), radius=0.02, color=(1,0,0,0.7))
        # self.scene.draw_debug_line(torch.tensor([self.env_bounds[0],self.env_bounds[1],1],device=self.device), torch.tensor([self.env_bounds[1],self.env_bounds[1],1],device=self.device), radius=0.02, color=(1,0,0,0.7))
        # self.scene.draw_debug_line(torch.tensor([self.env_bounds[1],self.env_bounds[1],1],device=self.device), torch.tensor([self.env_bounds[1],self.env_bounds[0],1],device=self.device), radius=0.02, color=(1,0,0,0.7))
        # self.scene.draw_debug_line(torch.tensor([self.env_bounds[1],self.env_bounds[0],1],device=self.device), torch.tensor([self.env_bounds[0],self.env_bounds[0],1],device=self.device), radius=0.02, color=(1,0,0,0.7))

        # self.scene.draw_debug_line(torch.tensor([self.obs_env_bounds[0],self.obs_env_bounds[0],1],device=self.device), torch.tensor([self.obs_env_bounds[0],self.obs_env_bounds[1],1],device=self.device), radius=0.02, color=(0,1,0,0.7))
        # self.scene.draw_debug_line(torch.tensor([self.obs_env_bounds[0],self.obs_env_bounds[1],1],device=self.device), torch.tensor([self.obs_env_bounds[1],self.obs_env_bounds[1],1],device=self.device), radius=0.02, color=(0,1,0,0.7))
        # self.scene.draw_debug_line(torch.tensor([self.obs_env_bounds[1],self.obs_env_bounds[1],1],device=self.device), torch.tensor([self.obs_env_bounds[1],self.obs_env_bounds[0],1],device=self.device), radius=0.02, color=(0,1,0,0.7))
        # self.scene.draw_debug_line(torch.tensor([self.obs_env_bounds[1],self.obs_env_bounds[0],1],device=self.device), torch.tensor([self.obs_env_bounds[0],self.obs_env_bounds[0],1],device=self.device), radius=0.02, color=(0,1,0,0.7))

        # self.scene.draw_debug_line(torch.tensor([self.target_env_bounds[0],self.target_env_bounds[0],1],device=self.device), torch.tensor([self.target_env_bounds[0],self.target_env_bounds[1],1],device=self.device), radius=0.02, color=(0,0,1,0.7))
        # self.scene.draw_debug_line(torch.tensor([self.target_env_bounds[0],self.target_env_bounds[1],1],device=self.device), torch.tensor([self.target_env_bounds[1],self.target_env_bounds[1],1],device=self.device), radius=0.02, color=(0,0,1,0.7))
        # self.scene.draw_debug_line(torch.tensor([self.target_env_bounds[1],self.target_env_bounds[1],1],device=self.device), torch.tensor([self.target_env_bounds[1],self.target_env_bounds[0],1],device=self.device), radius=0.02, color=(0,0,1,0.7))
        # self.scene.draw_debug_line(torch.tensor([self.target_env_bounds[1],self.target_env_bounds[0],1],device=self.device), torch.tensor([self.target_env_bounds[0],self.target_env_bounds[0],1],device=self.device), radius=0.02, color=(0,0,1,0.7))

        self.extras = SN()

        # initialize buffers
        self.init_goal_distance_buf = torch.zeros((self.num_envs,self.num_agents,1), device=gs.device, dtype=gs.tc_float)
        self.init_obstacles_distance_buf = torch.zeros((self.num_envs, self.num_agents, self.num_obstacles), device=gs.device, dtype=gs.tc_float)
        self.previous_goal_distance = torch.zeros((self.num_envs,self.num_agents,1), device=gs.device, dtype=gs.tc_float)

        self.init_formation_center_distance_buf = torch.zeros((self.num_envs,self.num_agents,1), device=gs.device, dtype=gs.tc_float)
        self.init_angle_to_leader_buf = torch.zeros((self.num_envs,self.num_agents,1), device=gs.device, dtype=gs.tc_float)
        self.init_distance_to_leader_buf = torch.zeros((self.num_envs,self.num_agents,1), device=gs.device, dtype=gs.tc_float)
        
        self.episode_length_buf = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_int)
        self.episode_return = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_float)
        self.episode_return_per_agent = torch.zeros((self.num_envs,self.num_rl_agents,1), device=gs.device, dtype=gs.tc_float)

        self.reward_functions,  self.episode_sums = dict(), dict()
        # Buffers to keep track of previous and current actions for reward calculations, initialized to zeros at the start of each episode
        self.prev_actions = torch.zeros((self.num_envs, self.num_rl_agents, self.num_actions), device=self.device, dtype=gs.tc_float)
        self.current_actions = torch.zeros((self.num_envs, self.num_rl_agents, self.num_actions), device=self.device, dtype=gs.tc_float)

        self.target_reached_non_rl_envs_idx = torch.zeros((self.num_envs), dtype=torch.bool, device=self.device)
        self.target_reached_rl_env_idx = torch.zeros((self.num_envs), dtype=torch.bool, device=self.device)

        for name in self.reward_cfg.type:
            #self.reward_scales[name] = self.dt
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = torch.zeros((self.num_envs,self.num_rl_agents,1), device=gs.device, dtype=gs.tc_float)

        # self.init_rovers_relative_distance_buf = torch.zeros((self.num_envs,self.num_agents, self.num_agents), device=gs.device, dtype=gs.tc_float)
        # self.reward_ovlp_distance = torch.zeros((self.num_envs, self.num_agents, self.num_agents), device=gs.device, dtype=gs.tc_float)
        # self.reward_ovstrch_distance = torch.zeros((self.num_envs, self.num_agents, self.num_agents), device=gs.device, dtype=gs.tc_float)
        # self.reward_scales = dict()


        # Collision setup
        if self.obstacles_enabled:
        #To improve the efficiency of the collision checking, we get all the geometry ids of the obstacles and store them in a tensor to avoid doing this operation every step in the collision checking function.
        #This way we can directly use this tensor to check for collisions with the obstacles in a vectorized way.
            obs_ids_list = []
            for obstacle in self.obstacles:
                for geom in obstacle.geoms:
                    obs_ids_list.append(geom.idx)
            
            # Convertimos a tensor y lo movemos a la GPU una sola vez
            self.all_obs_geoms_ids = torch.tensor(
                obs_ids_list, 
                dtype=gs.tc_int, 
                device=gs.device
            )
            # Nedded for the initial states, updated every step
            self._temp_obstacles_distance = self._get_rover_2_feature_distance(self.obstacle_pos, mode='2d',use_radii=True, radii=self.obstacle_radii, use_only_feature_radii=False)
        
        # Nedded for the initial states, updated every step
        self._temp_target_distance = self._get_rover_2_feature_distance(self.target_pos, mode='2d') 

        #To improve the efficiency of the collision checking, we get all the geometry ids of the agents and store them in a list of tensors to avoid doing this operation every step in the collision checking function.
        self.all_agent_geoms_ids = []
        for agent_idx in range(self.num_agents):
            agent_geoms = self.rover_mngr.rovers[agent_idx].agent.geoms
            agent_geoms_ids = torch.tensor([g.idx for g in agent_geoms], device=gs.device)
            self.all_agent_geoms_ids.append(agent_geoms_ids)

        self.was_collision_updated = False
                
        self._pre_run_setup()
        self.reset()

     
    def _pre_run_setup(self):

        #Function to wait for the objects to follow the physics and settle down before the simulation starts
        if self.entities_cfg.cloth.visualize:  
            self.cloth.get_cloth_closest_particle_to_robot_sphere(self.rover_mngr)
            self.cloth.fix_cloth_particles(rover_mngr=self.rover_mngr)

            # self.cloth_1.fix_particles(self.cloth_1.find_closest_particle((1, 1, 1.0)))
            # self.cloth_1.fix_particles(self.cloth_1.find_closest_particle((3, 3, 1.0)))
            # self.cloth_1.fix_particles(self.cloth_1.find_closest_particle((1, 3, 1.0)))
            # self.cloth_1.fix_particles(self.cloth_1.find_closest_particle((3, 1, 1.0)))

        load_env_time = 1/(self.dt*10)
        for i in range(int(load_env_time)):
            if self.env_cfg.show_viewer:  
                self.target.set_pos(self.target_pos, zero_velocity=True)
            if self.entities_cfg.cloth.visualize:
                self.cloth.update_motion(rover_mngr=self.rover_mngr)       
            
            self.scene.step()

    def _configure_mode(self) -> None:
        """Adjust the training environment parameters"""

        self.env_cfg = self.params.genesis_params
        self.rl_cfg = self.params.rl_params
        self.reward_cfg = self.rl_cfg.reward
        self.entities_cfg = self.env_cfg.entities

        self.num_states = self.rl_cfg.n_states
        self.num_actions = self.rl_cfg.n_actions
        self.num_agents = self.env_cfg.env.n_agents 

        self.non_rl_agent_id  = self.env_cfg.entities.rovers.ids
        self.non_rl_agent_leader_id = self.env_cfg.entities.rovers.leader_id

        mode_map = {
        'train': ('n_env', 'n_agents', 'max_steps_per_episode', 
                  'ratio', 'enable_obstacles', 'num_obstacles','n_agent_id'),
        'eval':  ('n_env_eval', 'num_agents_eval', 'max_steps_per_episode_eval', 
                  'ratio_eval', 'enable_obstacles_eval', 'num_obstacles_eval','n_agent_id_eval'),
        }

        env_attr, agent_attr, step_attr, ratio_attr, enable_obstacles_attr, num_obstacles_attr, agent_id_attr = mode_map[self.mode]
        
        self.num_envs           = getattr(self.rl_cfg, env_attr)
        self.num_rl_agents      = getattr(self.rl_cfg, agent_attr)
        self.rl_agent_id        = getattr(self.rl_cfg, agent_id_attr) 
        self.max_episode_length = getattr(self.rl_cfg, step_attr)

        self.rl_term_accessor_id = list(range(self.num_rl_agents))  #variable to access only tensors corresponding to rl agents 

        ratio = getattr(self.env_cfg.env, ratio_attr)

        X_RATIO = 1 * ratio 
        Y_RATIO = 1 * ratio           
        self.env_bounds_ratio = [X_RATIO, Y_RATIO]
        
        self.obstacles_enabled = getattr(self.env_cfg.env, enable_obstacles_attr)
        
        OBSTACLES_RADIUS_RANGE = None
        NUM_OBSTACLES = 0

        if self.obstacles_enabled:
            NUM_OBSTACLES = getattr(self.env_cfg.env, num_obstacles_attr)
            OBSTACLES_RADIUS_RANGE = [self.MIN_OBSTACLE_RADIUS, self.MAX_OBSTACLE_RADIUS] #from 20 cm to 40 cm   

        self.num_obstacles = NUM_OBSTACLES
        self.env_obstacle_radius_range = OBSTACLES_RADIUS_RANGE
       
        path_map = {
            True:  self.params.paths.evaluation,
            False: self.params.paths.training
        }

        self.log_path = path_map.get(self.params.eval)

    def _set_env_info(self):
        self.info = SN() # to store env info
        self.info.env_bounds = self.env_bounds
        self.info.obs_env_bounds = self.obs_env_bounds
        self.info.target_env_bounds = self.target_env_bounds
        self.info.num_obstacles = self.num_obstacles
        self.info.obstacles_radius_range = self.env_obstacle_radius_range
        self.info.num_agents = self.num_agents
        self.info.dt = self.dt
        self.info.num_envs = self.num_envs
        self.info.num_rl_agents = self.num_rl_agents
        self.info.max_episode_length = self.max_episode_length

    def _calculate_env_bounds(self):
        if self.num_agents == 1:
            env_bounds = [
                -ROVER_BASE.RADIUS*2 ,
                ROVER_BASE.RADIUS*2
                        ]
            self.env_bounds = env_bounds

            if self.obstacles_enabled:
                 
                obs_env_bounds = [
                    self.env_bounds[0]*5 ,
                    self.env_bounds[1]*5
                    ]
                
                self.obs_env_bounds = obs_env_bounds

            else:
                self.obs_env_bounds = env_bounds
               
            target_env_bounds = [
                self.obs_env_bounds[0] - ROVER_BASE.MIN_TARGET_PROXIMITY - self.GOAL_EXTRA_BOUNDARY, 
                self.obs_env_bounds[1] + ROVER_BASE.MIN_TARGET_PROXIMITY + self.GOAL_EXTRA_BOUNDARY
                ]
            self.target_env_bounds = target_env_bounds
            return
        
        cloth_bounds = self.cloth.info.cloth_bounds_generalized 
        env_bounds = [
            (cloth_bounds[0] - ROVER_BASE.RADIUS - ROVER_BASE.OBSTACLE_KEEP_OUT_RADIUS) * self.env_bounds_ratio[0], 
            (cloth_bounds[1] + ROVER_BASE.RADIUS + ROVER_BASE.OBSTACLE_KEEP_OUT_RADIUS) * self.env_bounds_ratio[1]
            ]
        self.env_bounds = env_bounds

        obs_env_bounds = [
            self.env_bounds[0] - self.MIN_DISTANCE_BETWEEN_OBSTACLES*self.MAX_OBSTACLES_ALIGNED - self.MAX_OBSTACLE_RADIUS*self.MAX_OBSTACLES_ALIGNED, 
            self.env_bounds[1] + self.MIN_DISTANCE_BETWEEN_OBSTACLES*self.MAX_OBSTACLES_ALIGNED + self.MAX_OBSTACLE_RADIUS*self.MAX_OBSTACLES_ALIGNED
            ]
        self.obs_env_bounds = obs_env_bounds

        target_env_bounds = [
            self.obs_env_bounds[0] - self.GOAL_EXTRA_BOUNDARY - self.MIN_DISTANCE_BETWEEN_GOAL_AND_OBSTACLE, 
            self.obs_env_bounds[1] + self.GOAL_EXTRA_BOUNDARY + self.MIN_DISTANCE_BETWEEN_GOAL_AND_OBSTACLE
            ]
        self.target_env_bounds = target_env_bounds # Adding a small margin to ensure goals are not placed on the boundary and away from the obstacles that are on the boundaries

    def curriculum_learning_update(self, init=False):
        if not getattr(self.rl_cfg, "curriculum_learning", False):
            self.is_curriculum_learning = True # Default to full difficulty if CL is off
            return
        
        if init:
            total_iters = {'train': self.rl_cfg.total_frames, 
                           'eval': int(self.rl_cfg.total_frames/self.rl_cfg.evaluation_interval)}
            self.learning_iteration = 0
            self.total_iters = total_iters[self.mode]
            self.is_curriculum_learning = False
            self.curriculm_learning_ratio = 3
            self.curriculum_learning_starting_iteration = int(self.total_iters/self.curriculm_learning_ratio)
            return  

        self.learning_iteration += 1
        self.is_curriculum_learning = self.learning_iteration >= self.curriculum_learning_starting_iteration


    def reset(self):
        self._reset_idx(torch.arange(self.num_envs, device=gs.device))
        if self.mode == 'eval':
            self.trajectory_recorder.clear_data()
            self.trajectory_recorder.set_goal_position(self.target_pos[..., :2])

            not_set_obstacles = self.rl_cfg.curriculum_learning and not self.is_curriculum_learning
            if not not_set_obstacles:
                self.trajectory_recorder.set_obstacles(obstacle_pos=self.obstacle_pos[...,:2],obstacle_radii=self.obstacle_radii)

            self.trajectory_recorder.record_step(current_rover_positions=self.rover_mngr.get_rovers_pos(to_tensor=True, mode='2d'))
        if self.num_rl_agents > 0:
            return self._get_states().reshape(self.num_envs*self.num_rl_agents, self.num_states)
        

    def _reset_idx(self, envs_idx):
        if len(envs_idx) == 0:
            return
        
        self._resample_target(envs_idx)
        self._resample_obstacles(envs_idx)
        self._reposition_obstacle_entities(envs_idx)

        if self.num_non_rl_agents == 3 and self.num_rl_agents == 1 and self.num_agents == 4: # only randomize when having only one RL agent 
            self.non_rl_agent_id, self.rl_agent_id = self.rover_mngr.update_rl_id() #randomize the agent position so it generalizes correctly

        self.rover_mngr.reset_rovers(envs_idx, self.target_pos.clone()[envs_idx])

        if self.entities_cfg.cloth.visualize:
            self.cloth.update_motion(rover_mngr=self.rover_mngr,envs_idx=envs_idx)

        self.init_goal_distance_buf[envs_idx] = self._get_rover_2_feature_distance(self.target_pos,env_idx=envs_idx, mode='2d')
        self.previous_goal_distance[envs_idx] = self._get_rover_2_feature_distance(self.target_pos,env_idx=envs_idx, mode='2d')
        self.init_obstacles_distance_buf[envs_idx] = self._get_rover_2_feature_distance(self.obstacle_pos, mode='2d',use_radii=True, radii=self.obstacle_radii,use_only_feature_radii=False, env_idx=envs_idx)#self._get_rover_2_feature_distance(self.obstacle_pos, mode='2d',use_radii=True, radii=self.obstacle_radii,use_only_feature_radii=True, env_idx=envs_idx)
        
        self.init_formation_center_distance_buf[envs_idx] = self._get_rover_2_feature_distance(self.rover_mngr.get_rovers_formation_center(), mode='2d', env_idx=envs_idx)

        self._temp_target_distance[envs_idx] = self._get_rover_2_feature_distance(self.target_pos, mode='2d',env_idx=envs_idx) 

        leader_pos = self.rover_mngr.get_rovers_pos(to_tensor=True, mode='3d')[:,self.env_cfg.entities.rovers.leader_id,:]
        self.init_angle_to_leader_buf[envs_idx] = self._get_angle_to_feature(leader_pos,env_idx=envs_idx)/torch.pi
        self.init_distance_to_leader_buf[envs_idx] = self._get_rover_2_feature_distance(leader_pos, mode='2d', env_idx=envs_idx)

        self.episode_length_buf[envs_idx] = 0     

        self.extras.episode = SN()

        for reward_type in self.reward_cfg.type:
            episode_sum = self.episode_sums[reward_type][envs_idx]
            if self.rl_cfg.has_rl_leader:
                episode_sum = episode_sum[:,1:] # if there is a leader that is not learning, we don't include its rewards in the episode sums that we log, since they are not relevant for the learning process and can be misleading when analyzing the results
            setattr(self.extras.episode, reward_type, (torch.mean(episode_sum).item()))
            self.episode_sums[reward_type][envs_idx] = 0.0

        episode_return = self.episode_return[envs_idx]
        if self.rl_cfg.has_rl_leader:
            episode_return -= self.episode_return_per_agent[envs_idx,0].squeeze(-1) # if there is a leader that is not learning, we subtract its return from the episode return that we log, since it is not relevant for the learning process and can be misleading when analyzing the results
        self.extras.episode.env_return = (torch.mean(episode_return).item())

        self.episode_return[envs_idx] = 0
        self.episode_return_per_agent[envs_idx] = 0

        # variables for reward calculations that need to keep track of previous step values, initialized to zeros at the start of each episode
        self.prev_actions[envs_idx] = 0
        self.current_actions[envs_idx] = 0


        self.target_reached_non_rl_envs_idx[envs_idx] = False
        self.target_reached_rl_env_idx[envs_idx] = False
        

        # self.extras["episode"] = {}
        # self.extras["episode"]["total_avg_return"] = (torch.mean(self.episode_return[envs_idx]).item()) #/ self.rl_cfg["max_steps_per_episode"])
        # self.extras["episode"]["total_avg_per_agent_return"] = (torch.mean(self.episode_return_per_agent[envs_idx]).item()) #/ self.rl_cfg["max_steps_per_episode"])
        # for key in self.episode_sums.keys():
        #     self.extras["episode"]["total_avg_rew_" + key] = (
        #         torch.mean(self.episode_sums[key][envs_idx]).item() #/ self.rl_cfg["max_steps_per_episode"]
        #     )
        #     self.episode_sums[key][envs_idx] = 0.0

        # self.reward_ovlp_distance[envs_idx] = self.rover_mngr.get_rover_2_rover_distance(env_idx=envs_idx, mode='2d') - self.reward_cfg["delta"]["ovlp"]
        # self.reward_ovstrch_distance[envs_idx] = self.rover_mngr.get_rover_2_rover_distance(env_idx=envs_idx, mode='2d') + self.reward_cfg["delta"]["ovstrch"]   

        # self.init_rovers_relative_distance_buf[envs_idx] = self.rover_mngr.get_rover_2_rover_distance(env_idx=envs_idx, mode='2d')

    def step_non_rl(self):
        rovers_vel = torch.zeros((self.num_envs, self.num_agents, self.num_actions), device=self.device)
        rl_vel = torch.zeros((self.num_envs, self.num_rl_agents, self.num_actions), device=self.device)
        if self.num_non_rl_agents > 0:
            states = self._get_non_rl_states()
            vel =  self.rover_mngr.step_rovers_ctrl(states, self.target_pos.clone()[..., :2], self.obstacle_pos.clone()[..., :2])
            rovers_vel[:,self.non_rl_agent_id,:] = vel
            leader_pos = self.rover_mngr.get_rovers_pos(to_tensor=True)[:, self.non_rl_agent_leader_id].squeeze(1).squeeze(0) 
            self.scene.draw_debug_sphere(leader_pos, radius=0.01, color=(1.0, 0.0, 0.0, 0.5))

        rovers_vel[:,self.rl_agent_id,:] = rl_vel
        self.rover_mngr.update_vel(rovers_vel) 

        self._update_target_position()

        self.scene.step()

        self._step_computation()

        _,_,_, dones_envs_idx = self._at_target()

        self._reset_idx(dones_envs_idx.nonzero(as_tuple=False).reshape(-1))

        return dones_envs_idx

    def step(self, actions):

        total_reward = torch.zeros_like(self.episode_return_per_agent) # N_envs x N_agents
        reset_envs_idx = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        active_envs_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        current_reset_idx = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        envs_states = torch.zeros((self.num_envs,self.num_rl_agents,self.num_states), dtype=gs.tc_float, device=self.device)

        actions = ROVER_BASE.normalize_action_range(actions)

        actions = actions.reshape(self.num_envs,self.num_rl_agents,self.num_actions)

        self.current_actions[:,self.rl_term_accessor_id, :] = actions
        
        K = self.rl_cfg.skipping_frames if self.rl_cfg.frame_skipping else 1

        for _ in range(K):

            rovers_vel = self._get_all_rovers_vel(actions)
            self.rover_mngr.update_vel(rovers_vel)

            self.episode_length_buf[~current_reset_idx] += 1

            self._update_target_position()

            if self.entities_cfg.cloth.visualize:
                self.cloth.update_motion(rover_mngr=self.rover_mngr)

            if self.entities_cfg.camera.record:
                for i in range(len(self.entities_cfg.camera.pos)):
                    self.camera[i].render()

            self.scene.step()

            self._step_computation()
            
            collision_envs_idx = self._check_collisions()
            rewards = self._rewards()
            _,_,_, dones_envs_idx = self._at_target()

            total_reward[active_envs_mask] += rewards[active_envs_mask]
            envs_states[active_envs_mask] = self._get_states()[active_envs_mask]

            timeout_envs_idx = (self.episode_length_buf >= self.max_episode_length)
            
            current_reset_idx = collision_envs_idx | dones_envs_idx | timeout_envs_idx
                
            reset_envs_idx = reset_envs_idx | current_reset_idx

            active_envs_mask = active_envs_mask & (~current_reset_idx)
            
            if torch.all(reset_envs_idx):
                break
        
        # final_states = self._get_states()
        
        # Update cumulative episode returns for logging
        self.episode_return_per_agent += total_reward
        self.episode_return += torch.sum(torch.sum(total_reward,dim=-1),dim=-1)

        # Populate extras dictionary with final/cumulative results
        self.extras.times_out = timeout_envs_idx.nonzero(as_tuple=False).reshape(-1)
        self.extras.collisions = collision_envs_idx.nonzero(as_tuple=False).reshape(-1)
        self.extras.dones = dones_envs_idx.nonzero(as_tuple=False).reshape(-1)
        self.extras.states = envs_states # Last state observed
        self.extras.actions = actions    # The single action commanded

        self.extras.times_out = timeout_envs_idx.unsqueeze(-1).expand(-1,self.num_rl_agents).reshape(self.num_envs*self.num_rl_agents)

        self.was_collision_updated = False

        if self.mode == 'eval':
            # self.trajectory_recorder.record_step(current_rover_positions=self.rover_mngr.get_rovers_pos(to_tensor=True, mode='2d'), goal_pos=self.target_pos[...,:2])
            self.trajectory_recorder.record_step(current_rover_positions=self.rover_mngr.get_rovers_pos(to_tensor=True, mode='2d'))

        self._reset_idx(reset_envs_idx.nonzero(as_tuple=False).reshape(-1))

        self.prev_actions[:,self.rl_term_accessor_id, :] = actions

        return envs_states.reshape(self.num_envs*self.num_rl_agents, self.num_states), \
               total_reward.reshape(self.num_envs*self.num_rl_agents), \
               reset_envs_idx.unsqueeze(-1).expand(-1,self.num_rl_agents).reshape(self.num_envs*self.num_rl_agents), \
               self.extras 
    
    def _get_all_rovers_vel(self,actions):
        '''
        This function combines the actions of the rl rovers and the non rl rovers
        '''
        vels = torch.zeros((self.num_envs, self.num_agents, self.num_actions), device=self.device)
        vels[:,self.rl_agent_id,:] = actions
        if self.num_non_rl_agents > 0:
            states = self._get_non_rl_states()
            vel =  self.rover_mngr.step_rovers_ctrl(states, self.target_pos.clone()[..., :2], self.obstacle_pos.clone()[..., :2])
            vel[self.target_reached_non_rl_envs_idx, :,:] = 0.0 # stop non rl agents that have reached the target to avoid them oscillating around the target and creating a more complex environment for the rl agent to learn
            vels[:,self.non_rl_agent_id,:] = vel
        return vels
    
    def _step_computation(self):
        # This function is to avoid repeated computations in reward functions, get states function, check collisions, and other functions.
        self._temp_target_distance = self._get_rover_2_feature_distance(self.target_pos, mode='2d')
        if self.obstacles_enabled:
            # self._temp_obstacle_distance_only_feature_radii = self._get_rover_2_feature_distance(self.obstacle_pos, mode='2d',use_radii=True, radii=self.obstacle_radii,use_only_feature_radii=True)
            self._temp_obstacles_distance = self._get_rover_2_feature_distance(self.obstacle_pos, mode='2d',use_radii=True, radii=self.obstacle_radii, use_only_feature_radii=False)
          
    def start_recording(self):
        if self.entities_cfg.camera.record:
            for i in range(len(self.entities_cfg.camera.pos)):
                self.camera[i].start_recording()
    
    def stop_recording(self):
        if self.entities_cfg.camera.record:
            for i in range(len(self.entities_cfg.camera.pos)):
                video_filename = f"{self.log_path}/{self.entities_cfg.camera.filename+str(i)}.mp4"
                self.camera[i].stop_recording(save_to_filename=video_filename, fps=60)

    def get_return(self):
        return self.episode_return.clone(), self.episode_return_per_agent.clone()
    
    def get_extras(self):
        return self.extras
    
    def get_rewards(self):
        return -self._reward_neighbor().squeeze(-1), -self._reward_target().squeeze(-1), -self._reward_obstacles().squeeze(-1)

    def _add_scene_entities(self):
        # add plane
        self.scene.add_entity(gs.morphs.Plane())

        # add target
        if self.env_cfg.show_viewer:
            self.target = self.scene.add_entity(
                morph=gs.morphs.Mesh(
                    file="meshes/sphere.obj",
                    scale=self.GOAL_RADIUS, #is also the scale
                    fixed=False,
                    collision=False,
                    pos=(-95,0,0.5),
                    euler= (0,0,0)
                ),
                surface=gs.surfaces.Rough(
                    diffuse_texture=gs.textures.ColorTexture(
                        color=(1.0, 0.5, 0.5),
                    ),
                ),
            )
        else:
            self.target = None

        self.cloth = ClothManager(self.scene, 
                                  self.entities_cfg,
                                  self.num_envs,
                                  position=(0,0),
                                  display=self.entities_cfg.cloth.visualize)
        
        self.rover_mngr = RoverManager(self.scene, 
                                       self.cloth.info, 
                                       self.logger, 
                                       num_rovers=self.num_agents, 
                                       num_envs=self.num_envs, 
                                       rover_params=self.entities_cfg.rovers, 
                                       comm_radius=self.rl_cfg.communication_radius,
                                       rl_ids=self.rl_agent_id,
                                       obs_radius=self.MAX_OBSTACLE_RADIUS)
        
        # self.cloth_1 = self.scene.add_entity(
        #                             material=gs.materials.PBD.Cloth(),
        #                             morph=gs.morphs.Mesh(
        #                                 file='meshes/cloth.obj',
        #                                 scale=2.0,
        #                                 pos=(2, 2, 0.5),
        #                                 euler=(0.0, 0, 0.0),
        #                             ),
        #                             surface=gs.surfaces.Default(
        #                                 color=(0.2, 0.4, 0.8, 1.0),
        #                                 vis_mode='visual',
        #                             )
        #                     )
        
    def _add_camera(self):
        if self.env_cfg.show_viewer:
            self.camera = []
            for i in range(len(self.entities_cfg.camera.pos)):
                self.camera.append(self.scene.add_camera(res    = (1280, 960),
                                                         pos    = self.entities_cfg.camera.pos[i],
                                                         lookat = self.entities_cfg.camera.lookat[i],
                                                         fov    = 30,
                                                         GUI    = self.entities_cfg.camera.render
                                                        )
                                    )
            
    def get_env_info(self):
        self.env_info = {}
        self.env_info["info"] = vars(self.info)
        self.env_info["entities"] = {}
        self.env_info["entities"]["cloth"] = vars(self.cloth.info)
        if self.camera is not None:
            self.env_info["entities"]["camera"] = {}
            for i in range(len(self.entities_cfg.camera.pos)):
                cam_str = "camera_"+str(i)
                self.env_info["entities"]["camera"][cam_str] = {
                    "pos": self.entities_cfg.camera.pos[i],
                    "lookat": self.entities_cfg.camera.lookat[i],
                    "render": self.entities_cfg.camera.render,
                    "record": self.entities_cfg.camera.record,
                    "filename": self.entities_cfg.camera.filename+str(i)+".mp4"
                }
        # self.env_info["entities"]["tracer_manager"] = {}
        # self.env_info["entities"]["tracer_manager"]["info"] = self.rover_mngr.info
        # for i in range(self.num_agents):
        #     tracer_str = "tracer_"+str(i)
        #     self.env_info["entities"]["tracer_manager"][tracer_str] = self.rover_mngr.tracers[i].info
        return self.env_info
    

    def _resample_obstacles(self, envs_ids, init=False):
         
        if not self.obstacles_enabled:
            if init:
                self.obstacle_radii = torch.empty((self.num_envs, self.num_obstacles), device=gs.device, dtype=gs.tc_float)
                self.obstacle_pos = torch.empty((self.num_envs, self.num_obstacles, 3), device=gs.device, dtype=gs.tc_float)
            return

        if init:
            min_obs_r, max_obs_r = self.env_obstacle_radius_range
            rand_range = max_obs_r - min_obs_r
            # Initialize radii once to maintain O(1) memory overhead during resets
            self.obstacle_radii = (torch.rand(1, self.num_obstacles, device=gs.device, dtype=gs.tc_float) * rand_range + min_obs_r).repeat(self.num_envs,1).contiguous()
            self.obstacle_pos = torch.zeros((self.num_envs, self.num_obstacles, 3), device=gs.device, dtype=gs.tc_float).contiguous()

        should_hide_obstacles = self.rl_cfg.curriculum_learning and not self.is_curriculum_learning
        if should_hide_obstacles:
            # Off-map displacement (e.g., 100 meters away)
            self.obstacle_pos[envs_ids, :, :2] = 100.0 
            self.obstacle_pos[envs_ids, :, 2] = self.OBSTACLE_Z_INIT_VALUE
            return 

        num_resample = envs_ids.numel()
        K = 15  # Oversampling factor: How many candidates to check per obstacle
        
        # Interpolating position: agent_pos + alpha * (target_pos - agent_pos)
        init_obstacle_count = self._handle_stategic_placement(envs_ids, num_resample, init)

        # Stochastic Sampling for Remaining Obstacles (idx 1 to N)
        out_min, out_max = self.obs_env_bounds[0] + self.MAX_OBSTACLE_RADIUS, self.obs_env_bounds[1] - self.MAX_OBSTACLE_RADIUS
        
        # Exclusion zone boundaries (Agent footprint)
        h_x = -(self.env_bounds[0] - self.MAX_OBSTACLE_RADIUS) #making value positive to make comparison more logical an easier to read
        h_y = self.env_bounds[1] + self.MAX_OBSTACLE_RADIUS

        for obs_idx in range(init_obstacle_count, self.num_obstacles):
            # Generate K candidates for this specific obstacle slot across all envs
            # Shape: [num_resample, K, 2]
            candidates = torch.rand((num_resample, K, 2), device=gs.device) * (out_max - out_min) + out_min
            
            # A. Agent Proximity Mask (True = Safe)
            is_outside_x = (candidates[..., 0] < -h_x) | (candidates[..., 0] > h_x)
            is_outside_y = (candidates[..., 1] < -h_y) | (candidates[..., 1] > h_y)
            safe_agent = is_outside_x | is_outside_y

            # B. Inter-Obstacle Mask (Check against previously placed obstacles 0 to obs_idx-1)
            # current_placed: [num_resample, obs_idx, 1, 2]
            # candidates: [num_resample, 1, K, 2]
            current_placed = self.obstacle_pos[envs_ids, :obs_idx].unsqueeze(2)
            cand_expanded = candidates.unsqueeze(1)
            
            dist_sq = torch.sum((current_placed[..., :2] - cand_expanded)**2, dim=-1)
            
            # Radii sum calculation
            r_placed = self.obstacle_radii[envs_ids, :obs_idx].unsqueeze(2) # [num_resample, obs_idx, 1]
            r_cand = self.obstacle_radii[envs_ids, obs_idx].view(-1, 1, 1)   # [num_resample, 1, 1]
            min_dist_sq = (r_placed + r_cand + self.MIN_DISTANCE_BETWEEN_OBSTACLES)**2
            
            # Any collision in the 'obs_idx' dimension makes that candidate 'False'
            safe_obs = ~torch.any(dist_sq < min_dist_sq, dim=1) 
            
            # C. Combined Mask and Selection
            total_safe_mask = safe_agent & safe_obs
            
            # Find the index of the first 'True' candidate for each environment
            # If no True found, argmax returns 0 (fallback)
            first_safe_idx = torch.argmax(total_safe_mask.to(torch.int), dim=1)
            
            # Batch assign the chosen candidates
            chosen_pos = candidates[torch.arange(num_resample), first_safe_idx]
            self.obstacle_pos[envs_ids, obs_idx, :2] = chosen_pos
            self.obstacle_pos[envs_ids, obs_idx, 2] = self.OBSTACLE_Z_INIT_VALUE

            if torch.all(~total_safe_mask):
                self.logger.warning(f"{WARNING_STR}: Could not place {obs_idx} obstacle in all environments")
    
        # self.obstacle_pos[1,0] = torch.tensor((-3,H_y-ROVER_BASE.OBSTACLE_KEEP_OUT_RADIUS, self.OBSTACLE_Z_INIT_VALUE), device=self.device)     
        # self.obstacle_pos[0,0] = torch.tensor((3,H_y-ROVER_BASE.OBSTACLE_KEEP_OUT_RADIUS, self.OBSTACLE_Z_INIT_VALUE), device=self.device)     

    def _handle_stategic_placement(self, envs_ids, num_resample, init):
        if self.mode != 'eval' or torch.randint(0, 2, (1,)).item() == 0:
            return 0

        if self.num_agents > 1:
            rovers_pos = self.rover_mngr.get_rovers_formation_center(env_idx=envs_ids, init=init)
        else:
            rovers_pos = self.rover_mngr.positions.squeeze(1) if init else self.rover_mngr.get_rovers_pos(to_tensor=True, mode='3d', env_idx=envs_ids).squeeze(1)
        
        # is_inside_x = (rovers_pos[..., 0] > self.env_bounds[0]) | (rovers_pos[..., 0] < self.env_bounds[1])
        # is_inside_y = (rovers_pos[..., 1] > self.env_bounds[0]) | (rovers_pos[..., 1] < self.env_bounds[1])
        # agent_inside_env_bounds = is_inside_x | is_inside_y

        direction_to_target_vector = self.target_pos[envs_ids, :2] - rovers_pos[..., :2]

        # if agent_inside_env_bounds:
            # Moves virtually rover pos to the env bounds limits so that the obstacles does not appear inside the env bounds
        b_min = self.env_bounds[0] 
        b_max = self.env_bounds[1]
    
        target_bound = torch.where(direction_to_target_vector > 0, b_max, b_min)
        
        eps = 1e-6
        t_axes = (target_bound - rovers_pos[..., :2]) / (direction_to_target_vector + eps)
        
        t_hit, _ = torch.min(t_axes, dim=-1, keepdim=True)
        
        rovers_pos[..., :2] = rovers_pos[..., :2] + t_hit * direction_to_target_vector

        # Placing first obstacle in between the agent and the target
        alpha = torch.rand(num_resample, 1, device=gs.device) * 0.25 + 0.2 # Alpha in [0.2, 0.45], is low because is farther away from the agent

        strategic_pos = rovers_pos[..., :2] + alpha * direction_to_target_vector
        
        self.obstacle_pos[envs_ids, 0, :2] = strategic_pos
        self.obstacle_pos[envs_ids, 0, 2] = self.OBSTACLE_Z_INIT_VALUE

        return 1


    def _reposition_obstacle_entities(self, envs_idx=None):
        if not self.obstacles_enabled:
            return
        envs_idx = self.num_envs if envs_idx == None else envs_idx
        obstacles_pose = self.obstacle_pos[envs_idx]
        for i in range(self.num_obstacles):
            self.obstacles[i].set_pos(obstacles_pose[:,i,:], envs_idx=envs_idx, zero_velocity=True)



    def _resample_target(self, envs_idx):
        """
        Vectorized goal resampling. Enforces goal placement outside agent boundaries 
        while ignoring obstacle constraints for initial environment setup.
        
        Args:
            envs_idx (Tensor): Indices of environments requiring target resampling.
        """
        num_envs = envs_idx.numel()
        # Assuming square area for simplicity
        out_min = self.target_env_bounds[0] 
        out_max = self.target_env_bounds[1]

        # Define Inner Exclusion Zone
        h_x = -self.obs_env_bounds[0] #making value positive to make comparison more logical an easier to read
        h_y = self.obs_env_bounds[1] 

        # Vectorized Candidate Generation
        # Generating Nx samples to ensure high probability of success in a single pass
        oversample_factor = 10
        candidate_pos = torch.rand((num_envs * oversample_factor, 2), device=gs.device) * (out_max - out_min) + out_min
        
        # Logical Masking for Inner Boundary Exclusion
        # Goal must be OUTSIDE [-h_x, h_x] and [-h_y, h_y]
        is_outside_x = (candidate_pos[:, 0] < -h_x) | (candidate_pos[:, 0] > h_x)
        is_outside_y = (candidate_pos[:, 1] < -h_y) | (candidate_pos[:, 1] > h_y)
        valid_mask = is_outside_x | is_outside_y

        # Efficient Assignment (Avoids while-loops)
        # We reshape and take the first valid candidate per environment
        candidate_pos = candidate_pos.view(num_envs, oversample_factor, 2)
        valid_mask = valid_mask.view(num_envs, oversample_factor)

        # Find first index where valid_mask is True for each env
        # Use a large fill value for invalid envs to catch errors
        first_valid_idx = torch.argmax(valid_mask.to(torch.int), dim=1)
        
        # Final Position Tensor Construction
        final_targets = candidate_pos[torch.arange(num_envs), first_valid_idx]
        z_coords = torch.ones((num_envs, 1), device=gs.device)
        
        self.target_pos[envs_idx] = torch.cat([final_targets, z_coords], dim=-1)

        if torch.all(~valid_mask):
            self.logger.warning(f"{WARNING_STR}: Failed to place new goals in all environments all")

    def _update_target_position(self):
        if self.env_cfg.show_viewer:
            # if self.mode == 'eval':
            #     self.target_pos = self.target_pos + self.target_pos*self.dt*0.03 #move target in eval to show that the rovers are following it, this is not used for training    
            self.target.set_pos(self.target_pos, zero_velocity=True)


    def _add_obstacle_entities(self):

        if not self.obstacles_enabled:
            return
        
        self.obstacles = []
        fixed_obstacle = False
        if self.mode == 'eval':
            fixed_obstacle = True
        for i in range(self.num_obstacles):
            self.obstacles.append(self.scene.add_entity(
                    morph=gs.morphs.Cylinder(pos=self.obstacle_pos[0,i].cpu().numpy(),
                                    visualization=self.env_cfg.show_viewer,
                                    height=self.OBSTACLE_HEIGHT,
                                    radius=self.obstacle_radii[0,i].cpu().numpy(),
                                    fixed=fixed_obstacle),
            ))  
        

    def _get_rover_2_feature_distance(self, feature_pos, radii=0, use_radii=False, mode='3d', env_idx=None, use_only_feature_radii=False): #get distance to obstacles or target
        rover_pos = self.rover_mngr.get_rovers_pos(to_tensor=True, mode=mode)

        if feature_pos.dim() == 2:
            feature_pos = feature_pos.unsqueeze(1)

        if mode == '2d':
            # Slicing a [E, R, 2] y [E, N, 2]
            feature_pos = feature_pos[..., :2]
        
        feature_pos = feature_pos.unsqueeze(1) 
        rover_pos.unsqueeze_(2)
        difference = rover_pos - feature_pos
        distances = torch.linalg.norm(difference, dim=-1)

        if use_radii:
            rover_radii = self.rover_mngr.ROVERS_RADII
            if use_only_feature_radii:
                rover_radii = torch.zeros((self.num_envs,self.num_agents,1), device=gs.device, dtype=gs.tc_float)
            radii_distances = rover_radii + radii.unsqueeze(1)
            distances = distances - radii_distances


        if env_idx != None:
            distances = distances[env_idx]

        return distances
    
    
    def _get_angle_to_feature(self, feature_pos, env_idx=None): 
        rover_pos = self.rover_mngr.get_rovers_pos(to_tensor=True, mode='2d')
        rovers_heading =  self.rover_mngr.get_rovers_heading()

        if feature_pos.dim() == 2:
            feature_pos = feature_pos.unsqueeze(1)

        feature_pos = feature_pos[..., :2]

        rover_pos.unsqueeze_(2) 
        target_expanded = feature_pos.unsqueeze(1) 
        
        delta_vector = target_expanded - rover_pos

        delta_y = delta_vector[..., 1]
        delta_x = delta_vector[..., 0] 
                
        global_angle =  torch.atan2(delta_y, delta_x)
        relative_angle = global_angle - rovers_heading

        relative_angle = (relative_angle + torch.pi) % (2 * torch.pi) - torch.pi  # normalized angle [-pi, pi]

        if env_idx != None:
            relative_angle = relative_angle[env_idx]
    
        return relative_angle


    def _check_collisions(self):
        
        if self.was_collision_updated:
            return self.is_collision

        collision_mask_obstacles = torch.zeros((self.num_envs,self.num_agents), dtype=torch.bool, device=gs.device)
        collision_mask_agents = torch.zeros((self.num_envs,self.num_agents), dtype=torch.bool, device=gs.device)

        if self.env_cfg.env.use_genesis_collision:

            contact_info = self.scene.rigid_solver.collider.get_contacts()

            geom_a_ptr = contact_info['geom_a'] 
            geom_b_ptr = contact_info['geom_b']

            if self.obstacles_enabled:
                for agent_idx in range(self.num_agents):
                    agent_geoms_ids = self.all_agent_geoms_ids[agent_idx] 
                    
                    is_agent_in_a = torch.isin(geom_a_ptr, agent_geoms_ids)
                    is_agent_in_b = torch.isin(geom_b_ptr, agent_geoms_ids)
                    
                    is_obs_in_a = torch.isin(geom_a_ptr, self.all_obs_geoms_ids)
                    is_obs_in_b = torch.isin(geom_b_ptr, self.all_obs_geoms_ids)
                    
                    hit = (is_agent_in_a & is_obs_in_b) | (is_agent_in_b & is_obs_in_a)
                    
                    collision_mask_obstacles[:, agent_idx] = hit.any(dim=-1)
            
            if self.num_agents > 1:
                for agent_idx in range(self.num_agents):
                    agent_geoms_ids = self.all_agent_geoms_ids[agent_idx]
                    
                    for other_agent_idx in range(agent_idx + 1, self.num_agents):
                        other_agent_geoms_ids = self.all_agent_geoms_ids[other_agent_idx]
                        
                        is_agent_in_a = torch.isin(geom_a_ptr, agent_geoms_ids)
                        is_agent_in_b = torch.isin(geom_b_ptr, agent_geoms_ids)
                        
                        is_other_in_a = torch.isin(geom_a_ptr, other_agent_geoms_ids)
                        is_other_in_b = torch.isin(geom_b_ptr, other_agent_geoms_ids)
                        
                        hit = (is_agent_in_a & is_other_in_b) | (is_agent_in_b & is_other_in_a)
                        
                        collision_mask_agents[:, agent_idx] |= hit.any(dim=-1)
                        collision_mask_agents[:, other_agent_idx] |= hit.any(dim=-1)
        
        else: 
            if self.obstacles_enabled:
                obstacle_distance = self._temp_obstacles_distance.clone()#self._get_rover_2_feature_distance(self.obstacle_pos, mode='2d',use_radii=True, radii=self.obstacle_radii, use_only_feature_radii=False)
                collision_mask_obstacles = torch.any(obstacle_distance <= self.COLLISION_THRESHOLD, dim=-1)
            
            if self.num_agents > 1:
                agent_distance = self.rover_mngr.get_rover_2_rover_distance(mode='2d', use_radii=True)
                collision_mask_agents = torch.any(agent_distance <= self.COLLISION_THRESHOLD, dim=-1)

        collision_mask = collision_mask_obstacles | collision_mask_agents

        self.is_collision = torch.any(collision_mask,dim=-1)
        self.was_collision_updated = True

        return self.is_collision

    def _get_states(self):
        '''
            x = [vel, goal(distance, angle), neighbor(distance, angle, detected), obstacles(distance,angle, detected), formation_center(distance, angle)]
        '''
        # vel (x,y,w)
        rovers_vel = self.rover_mngr.get_rovers_vel(to_tensor=True, mode='2d')[:,self.rl_agent_id,:]

        # goal (distance, angle)
        target_distance = self._temp_target_distance.clone()[:,self.rl_agent_id,:] #self._get_rover_2_feature_distance(self.target_pos, mode='2d')[:,self.rl_agent_id,:]
        target_distance = torch.clamp(target_distance / self.init_goal_distance_buf[:,self.rl_agent_id,:], 0.0, 1.0)
        target_angle = self._get_angle_to_feature(self.target_pos)[:,self.rl_agent_id,:]/torch.pi  # normalized angle [-1, 1]

        # Neighbor (distance, angle, detection)
        neighbor_distance = torch.ones((self.num_envs, self.num_rl_agents,1), device=gs.device, dtype=gs.tc_float)
        neighbor_angle = torch.zeros((self.num_envs, self.num_rl_agents, 1), device=gs.device, dtype=gs.tc_float)
        neighbor_detected = torch.zeros((self.num_envs, self.num_rl_agents, 1), device=gs.device, dtype=gs.tc_float)

        rovers_distances = self.rover_mngr.get_rover_2_rover_distance(mode='2d')[:,self.rl_agent_id,:]
        rovers_angle = self._get_angle_to_feature(self.rover_mngr.get_rovers_pos(to_tensor=True, mode='2d'))[:,self.rl_agent_id,:]/torch.pi 
        _, rovers_min_distances_idx = torch.min(rovers_distances, dim=-1, keepdim=True)

        rovers_neigh_distances = torch.gather(input=rovers_distances, dim=-1, index=rovers_min_distances_idx)
        rovers_neigh_angles = torch.gather(input=rovers_angle, dim=-1, index=rovers_min_distances_idx)

        neighbor_idx = (rovers_neigh_distances <=  self.rl_cfg.communication_radius)

        neighbor_distance[neighbor_idx] = torch.clamp(rovers_neigh_distances[neighbor_idx] / self.rl_cfg.communication_radius, 0.0, 1.0)
        neighbor_angle[neighbor_idx] = rovers_neigh_angles[neighbor_idx]
        neighbor_detected[neighbor_idx] = 1.0


        # Obstacles (distance. angle. detection)
        obstacle_distance = torch.ones((self.num_envs, self.num_rl_agents,1), device=gs.device, dtype=gs.tc_float)
        obstacle_angle = torch.zeros((self.num_envs, self.num_rl_agents, 1), device=gs.device, dtype=gs.tc_float)
        obstacle_detected = torch.zeros((self.num_envs, self.num_rl_agents, 1), device=gs.device, dtype=gs.tc_float)

        if self.obstacles_enabled:
            
            obstacles_distances = self._temp_obstacles_distance.clone()[:,self.rl_agent_id,:] #self._get_rover_2_feature_distance(self.obstacle_pos, mode='2d',use_radii=True, radii=self.obstacle_radii,use_only_feature_radii=True)[:,self.rl_agent_id,:]
            obstacles_angles = self._get_angle_to_feature(self.obstacle_pos)[:,self.rl_agent_id,:]/torch.pi

            _, obstacles_min_distances_idx = torch.min(obstacles_distances, dim=-1, keepdim=True)

            temp_obstacle_distance = torch.gather(input=obstacles_distances, dim=-1, index=obstacles_min_distances_idx)
            temp_obstacle_angle = torch.gather(input=obstacles_angles, dim=-1, index=obstacles_min_distances_idx)
            temp_init_obstacle_distance = torch.gather(input=self.init_obstacles_distance_buf[:,self.rl_agent_id,:], dim=-1, index=obstacles_min_distances_idx)

            obstacles_idx = (temp_obstacle_distance  <= self.reward_cfg.distances.obs)

            obstacle_distance[obstacles_idx] = torch.clamp(temp_obstacle_distance[obstacles_idx] / temp_init_obstacle_distance[obstacles_idx] , 0.0, 1.0)
            obstacle_angle[obstacles_idx] = temp_obstacle_angle[obstacles_idx]
            obstacle_detected[obstacles_idx] = 1    


        # Fromation center (distance, angle) 
        formation_center_distance = torch.zeros((self.num_envs, self.num_rl_agents,1), device=gs.device, dtype=gs.tc_float) 
        formation_center_angle = torch.zeros((self.num_envs, self.num_rl_agents, 1), device=gs.device, dtype=gs.tc_float)

        if self.num_agents > 1:
            formation_center = self.rover_mngr.get_rovers_formation_center()       
            formation_center_distance_not_norm = self._get_rover_2_feature_distance(formation_center, mode='2d')[:,self.rl_agent_id,:]
            formation_center_distance = torch.clamp(formation_center_distance_not_norm / self.init_formation_center_distance_buf[:,self.rl_agent_id,:] , 0.0, 1.0)
            formation_center_angle = self._get_angle_to_feature(formation_center)[:,self.rl_agent_id,:]/torch.pi


        leader_pos = self.rover_mngr.get_rovers_pos(to_tensor=True, mode='3d')[:,self.env_cfg.entities.rovers.leader_id,:]
        leader_distance = self._get_rover_2_feature_distance(leader_pos, mode='2d')
        leader_distance = torch.clamp(leader_distance / self.init_distance_to_leader_buf[:,self.rl_agent_id,:], 0.0, 1.0)
        leader_angle = self._get_angle_to_feature(leader_pos)/torch.pi

        # replace leader distance and angle for target distance and angle 
        leader_distance[:,self.env_cfg.entities.rovers.leader_id,:] = target_distance[:,self.env_cfg.entities.rovers.leader_id,:] 
        leader_angle[:,self.env_cfg.entities.rovers.leader_id,:] = target_angle[:,self.env_cfg.entities.rovers.leader_id,:] 

   
        # states =torch.cat((rovers_vel,
        #                    target_distance,
        #                    target_angle,
        #                    neighbor_distance,
        #                    neighbor_angle,
        #                    neighbor_detected,
        #                    obstacle_distance,
        #                    obstacle_angle,
        #                    obstacle_detected,
        #                    formation_center_distance,
        #                    formation_center_angle),
        #            dim=-1
        #         )
        
        states =torch.cat((rovers_vel,
                           leader_distance,
                           leader_angle,
                           neighbor_distance,
                           neighbor_angle,
                           neighbor_detected,
                           obstacle_distance,
                           obstacle_angle,
                           obstacle_detected,
                           formation_center_distance,
                           formation_center_angle),
                   dim=-1
                )
       
        return states
    # def _get_states(self):
    #     '''
    #         x = [pos, vel, goal(distance, angle), obstacles(distance,angle, detected), neigh_pos (closest distance, angle, detected)]
    #     '''
    #     # pos (x.y)
    #     rovers_pos = self.rover_mngr.get_rovers_pos(to_tensor=True, mode='2d')
    #     # vel (x,y,w)
    #     rovers_vel = self.rover_mngr.get_rovers_vel(to_tensor=True, mode='2d')
    #     # goal (distance, angle)
    #     target_distance = self._get_rover_2_feature_distance(self.target_pos, mode='2d')
    #     target_in_distance_idx = (target_distance <= self.init_goal_distance_buf)
    #     target_distance[target_in_distance_idx] /= self.init_goal_distance_buf[target_in_distance_idx]
    #     target_distance[~target_in_distance_idx] = 1.0 
    #     target_angle = self._get_angle_to_feature(self.target_pos)/torch.pi

    #     # Obstacles (distance. angle. detection)
    #     if not self.obstacles_enabled:
    #         obstacle_distance = torch.ones((self.num_envs, self.num_agents,1), device=gs.device, dtype=gs.tc_float)
    #         obstacle_angle = torch.zeros((self.num_envs, self.num_agents, 1), device=gs.device, dtype=gs.tc_float)
    #         obstacle_detected = torch.zeros((self.num_envs, self.num_agents, 1), device=gs.device, dtype=gs.tc_float)
    #     else:
    #         obstacles_distances = self._get_rover_2_feature_distance(self.obstacle_pos, mode='2d',use_radii=True, radii=self.obstacle_radii,use_only_feature_radii=True)
    #         obstacles_angles = self._get_angle_to_feature(self.obstacle_pos)/torch.pi
    #         obstacle_detected = torch.zeros((self.num_envs, self.num_agents, 1), device=gs.device, dtype=gs.tc_float)

    #         _, obstacles_min_distances_idx = torch.min(obstacles_distances, dim=2)

    #         index_prepared = obstacles_min_distances_idx.unsqueeze(2)
    #         obstacle_distance = torch.gather(input=obstacles_distances, dim=2, index=index_prepared)
    #         obstacle_angle = torch.gather(input=obstacles_angles, dim=2, index=index_prepared)
    #         init_obstacle_distance = torch.gather(input=self.init_obstacles_distance_buf, dim=2, index=index_prepared)

    #         obstacles_idx = (obstacle_distance  <= self.reward_cfg["distances"]["obs"])

    #         obstacle_distance[obstacles_idx] /= init_obstacle_distance[obstacles_idx] 

    #         obstacle_distance[~obstacles_idx] = 1.0
    #         obstacle_angle[~obstacles_idx] = 0.0
    #         obstacle_detected[obstacles_idx] = 1         

    #     # Neighbor (distance, angle, detection)
    #     rovers_distances = self.rover_mngr.get_rover_2_rover_distance(mode='2d')
    #     _, rovers_min_distances_idx = torch.min(rovers_distances, dim=2)

    #     rovers_index_prepared = rovers_min_distances_idx.unsqueeze(2)
    #     rovers_neigh_distances = torch.gather(input=rovers_distances, dim=2, index=rovers_index_prepared)

    #     tracers_comm_idx = (rovers_neigh_distances <=  self.rl_cfg.communication_radius)
    #     rovers_neigh_distances[tracers_comm_idx] /= self.rl_cfg.communication_radius
    #     rovers_neigh_distances[~tracers_comm_idx] = 1.0
    #     rovers_pos_clone = self.rover_mngr.get_rovers_pos(to_tensor=True, mode='2d')
    #     rovers_index_prepared_angle = rovers_index_prepared.repeat(1,1,2)
    #     rovers_neigh_pos = torch.gather(input=rovers_pos_clone, dim=1, index=rovers_index_prepared_angle)

    #     rovers_neigh_angle = self._get_angle_to_feature(rovers_neigh_pos)
    #     rovers_neigh_angle = torch.gather(input=rovers_neigh_angle, dim=2, index=rovers_index_prepared)
    #     rovers_neigh_angle[tracers_comm_idx] /= torch.pi
    #     rovers_neigh_angle[~tracers_comm_idx] = 0.0

    #     rovers_neigh_detected = torch.zeros((self.num_envs, self.num_agents,1), device=gs.device, dtype=gs.tc_float)
    #     rovers_neigh_detected[tracers_comm_idx] = 1.0


    #     states =torch.cat((rovers_pos,
    #                        rovers_vel,
    #                        target_distance,
    #                        target_angle,
    #                        obstacle_distance,
    #                        obstacle_angle,
    #                        obstacle_detected,
    #                        rovers_neigh_distances,
    #                        rovers_neigh_angle,
    #                        rovers_neigh_detected),
    #                dim=-1
    #             )
    #     return states
        
    def _get_non_rl_states(self):
        rovers_pos = self.rover_mngr.get_rovers_pos(to_tensor=True, mode='2d')[:,self.non_rl_agent_id,:]
        heading = self.rover_mngr.get_rovers_heading()[:,self.non_rl_agent_id,:]
        states = torch.cat((rovers_pos,heading), dim=-1)
        return states


    def _at_target(self):

        target_distance = self._temp_target_distance.clone() #self._get_rover_2_feature_distance(self.target_pos, mode='2d')

        target_distance_idx = (self.reward_cfg.distances.goal < target_distance)
        target_reached_idx = (target_distance < self.reward_cfg.distances.goal)

        target_reached_envs_idx = torch.any(torch.any(target_reached_idx,dim=-1),dim=-1)

        # if self.num_rl_agents == 1 and self.num_agents == 1:         
        #     target_reached_envs_idx = torch.any(torch.any(target_reached_idx,dim=-1),dim=-1)

        # else:
        #     target_distance_non_rl_agents = target_distance[:,self.non_rl_agent_id,:]
        #     target_distance_rl_agents = target_distance[:,self.rl_agent_id,:] - self.init_distance_to_leader_buf[:,self.rl_agent_id,:] # we add the initial distance to the leader for the rl agents because we want to give them the reward of reaching the target when they reach the formation center, this is because in the formation control task, the target is the formation center

        #     target_reached_non_rl_idx = (target_distance_non_rl_agents < self.reward_cfg.distances.goal) 
        #     target_reached_non_rl_envs_idx = torch.any(torch.any(target_reached_non_rl_idx,dim=-1),dim=-1)

        #     target_reached_rl_idx = (target_distance_rl_agents < self.reward_cfg.distances.goal) 
        #     target_reached_rl_envs_idx = torch.any(torch.any(target_reached_rl_idx,dim=-1),dim=-1) # TODO: change this for rl agents > 1, it should be torch.all

        #     target_reached_envs_idx = (target_reached_non_rl_envs_idx & target_reached_rl_envs_idx)

        #     self.target_reached_rl_env_idx = target_reached_rl_envs_idx
        #     self.target_reached_non_rl_envs_idx = target_reached_non_rl_envs_idx
           

        return target_distance, target_distance_idx, target_reached_idx, target_reached_envs_idx

    
    def _agent_target_masks(self): # returns the mask to the target of non rl agents, and rl agents 
        return self.target_reached_rl_env_idx, self.target_reached_non_rl_envs_idx

    #-------------------- Reward functions --------------------#

    def _rewards(self):
        reward = torch.zeros((self.num_envs, self.num_rl_agents,1),device=gs.device, dtype=gs.tc_float)
        for name, reward_func in self.reward_functions.items():
            rew = reward_func() #* self.reward_scales[name]
            reward += rew
            self.episode_sums[name] += rew

        # reward_neighbor = self._reward_neighbor()
        # reward_target = self._reward_target()
        # reward_obstacle = self._reward_obstacles()

        return reward

    def _reward_neighbor(self):
        reward_neigh_collision = self._reward_neighbor_collision()
        # reward_neigh_formation = self._reward_neighbor_formation()

        return reward_neigh_collision #+ reward_neigh_formation

    def _reward_obstacles(self):
        obstacle_reward = torch.zeros((self.num_envs, self.num_rl_agents,1), device=gs.device, dtype=gs.tc_float)

        if self.obstacles_enabled:
            obstacles_distances =  self._temp_obstacles_distance.clone()[:,self.rl_agent_id,:] #self._get_rover_2_feature_distance(self.obstacle_pos, mode='2d',use_radii=True, radii=self.obstacle_radii,use_only_feature_radii=True)[:,self.rl_agent_id,:] 
            _, obstacles_min_distances_idx = torch.min(obstacles_distances, dim=-1, keepdim=True)
  
            obstacle_distance = torch.gather(input=obstacles_distances, dim=-1, index=obstacles_min_distances_idx)

            is_within_obs = (obstacle_distance  <= self.reward_cfg.distances.obs)

            is_unsafe = (obstacle_distance  <= self.reward_cfg.distances.safe) & is_within_obs

            is_collision = self._check_collisions()

            upper_bound = self.reward_cfg.distances.safe * self.reward_cfg.weights.obs_radius_factor
            is_near = (obstacle_distance  <= upper_bound) & (obstacle_distance > self.reward_cfg.distances.safe) & is_within_obs

            obstacle_reward[is_unsafe] = -self.reward_cfg.weights.obs_unsafe
            obstacle_reward[is_near] = -self.reward_cfg.weights.obs_near
            obstacle_reward[is_collision] = -self.reward_cfg.weights.obs_crash

        return obstacle_reward

    def _reward_target(self): #reward for a single agent reaching the target
        target_reward = torch.zeros((self.num_envs, self.num_rl_agents,1), device=gs.device, dtype=gs.tc_float)

        target_distance, _, target_reached_idx, _ = self._at_target()

        diff_distance = self.previous_goal_distance[:,self.rl_agent_id,:] - target_distance[:,self.rl_agent_id,:] 

        reward_in_target_distance = self.reward_cfg.weights.goal*diff_distance

        # if self.num_agents > 1 and self.num_rl_agents == 1 or self.rl_cfg.has_rl_leader:
        #     is_rl_reached_target, is_non_rl_reached_target = self._agent_target_masks()
        #     rl_not_reached_target = (is_non_rl_reached_target & ~is_rl_reached_target)
        #     target_reward[rl_not_reached_target] -= self.reward_cfg.weights.non_rl_reach_goal

        target_reward[~target_reached_idx[:,self.rl_agent_id,:]] = reward_in_target_distance[~target_reached_idx[:,self.rl_agent_id,:]]
        target_reward[~target_reached_idx[:,self.rl_agent_id,:]] -= self.reward_cfg.weights.time_penalty
        target_reward[target_reached_idx[:,self.rl_agent_id,:]] = self.reward_cfg.weights.reach_goal

        self.previous_goal_distance  = target_distance.clone()

        return target_reward    
    
    def _reward_target_leader(self): #reward for a single agent reaching the target
        target_reward = torch.zeros((self.num_envs, self.num_rl_agents,1), device=gs.device, dtype=gs.tc_float)

        target_distance, _, target_reached_idx, _ = self._at_target()

        target_reached_idx[:,self.rl_agent_id,:] =  target_reached_idx[:,self.env_cfg.entities.rovers.leader_id,:] 

        diff_distance = self.previous_goal_distance[:,self.rl_agent_id,:] - target_distance[:,self.rl_agent_id,:] 

        diff_distance_leader = torch.zeros_like(diff_distance)

        diff_distance_leader[:,self.rl_agent_id,:] = diff_distance[:,self.env_cfg.entities.rovers.leader_id,:]

        reward_in_target_distance = self.reward_cfg.weights.goal*diff_distance_leader

        target_reward[~target_reached_idx[:,self.rl_agent_id,:]] = reward_in_target_distance[~target_reached_idx[:,self.rl_agent_id,:]]
        target_reward[~target_reached_idx[:,self.rl_agent_id,:]] -= self.reward_cfg.weights.time_penalty
        target_reward[target_reached_idx[:,self.rl_agent_id,:]] = self.reward_cfg.weights.reach_goal

        self.previous_goal_distance  = target_distance.clone()

        return target_reward    

    
    def _reward_neighbor_collision(self):
        neighbor_collision_reward = torch.zeros((self.num_envs, self.num_rl_agents,1), device=gs.device, dtype=gs.tc_float)
        rovers_distances = self.rover_mngr.get_rover_2_rover_distance(mode='2d')[:,self.rl_agent_id,:]
        _, rovers_min_distances_idx = torch.min(rovers_distances, dim=-1, keepdim=True)

        closest_rover = torch.gather(input=rovers_distances, dim=-1, index=rovers_min_distances_idx)

        is_outside_obs = (closest_rover  > self.rl_cfg.communication_radius)

        is_within_obs = (closest_rover  <= self.rl_cfg.communication_radius)

        is_unsafe = (closest_rover  <= self.reward_cfg.distances.safe) & is_within_obs
        is_collision = self._check_collisions()

        upper_bound = self.reward_cfg.distances.safe * self.reward_cfg.weights.neigh_radius_factor
        is_near = (closest_rover  <= upper_bound) & (closest_rover > self.reward_cfg.distances.safe) & is_within_obs

        is_far = (closest_rover > upper_bound) & is_within_obs

        neighbor_collision_reward[is_near] = self.reward_cfg.weights.neigh_near  # give insentive to be close to neighbors but not too much
        neighbor_collision_reward[is_far] = -self.reward_cfg.weights.neigh_far  
        neighbor_collision_reward[is_outside_obs] = -self.reward_cfg.weights.neigh_unsafe
        neighbor_collision_reward[is_unsafe] = -self.reward_cfg.weights.neigh_unsafe
        neighbor_collision_reward[is_collision] = -self.reward_cfg.weights.neigh_collision

        return neighbor_collision_reward

    def _reward_formation(self):

        formation_reward = torch.zeros((self.num_envs, self.num_rl_agents,1), device=gs.device, dtype=gs.tc_float)

        formation_center = self.rover_mngr.get_rovers_formation_center()   
        formation_center_distance_not_norm = self._get_rover_2_feature_distance(formation_center, mode='2d')[:,self.rl_agent_id,:]
        formation_center_distance = formation_center_distance_not_norm / self.init_formation_center_distance_buf[:,self.rl_agent_id,:]

        is_far = (formation_center_distance >= self.reward_cfg.distances.formation_center_far)
        is_near = (formation_center_distance <= self.reward_cfg.distances.formation_center_near)
        is_within_threshold = (formation_center_distance > self.reward_cfg.distances.formation_center_near) & (formation_center_distance <= self.reward_cfg.distances.formation_center_threshold)

        formation_reward[is_near] = -self.reward_cfg.weights.formation_center_near  # give insentive to be close to neighbors but not too much
        formation_reward[is_far] = -self.reward_cfg.weights.formation_center_far  
        formation_reward[is_within_threshold] = self.reward_cfg.weights.formation_center_threshold

        return formation_reward

        # neighbor_formation_reward = torch.zeros((self.num_envs, self.num_rl_agents,1), device=gs.device, dtype=gs.tc_float)

        # rovers_distances = self.rover_mngr.get_rover_2_rover_distance(mode='2d')

        # ovlp_idx = (rovers_distances < self.reward_ovlp_distance) & (rovers_distances > self.reward_cfg.distances.safe)
        # ovlp_idx = torch.any(ovlp_idx, dim=-1, keepdim=True)

        # ovstrch_idx = (self.reward_ovstrch_distance < rovers_distances)
        # ovstrch_idx = torch.any(ovstrch_idx, dim=-1, keepdim=True)

        # neighbor_formation_reward[ovlp_idx] = self.reward_cfg.weights.ovlp
        # neighbor_formation_reward[ovstrch_idx] = self.reward_cfg.weights.ovstrch

        # return neighbor_formation_reward  

    def _reward_leader_angle(self):
        leader_follower_reward = torch.zeros((self.num_envs, self.num_rl_agents,1), device=gs.device, dtype=gs.tc_float)

        leader_pos = self.rover_mngr.get_rovers_pos(to_tensor=True, mode='2d')[:,self.env_cfg.entities.rovers.leader_id,:]

        angle_to_leader = self._get_angle_to_feature(leader_pos)[:,self.rl_agent_id,:]/torch.pi

        angle_to_leader_diff = torch.abs(angle_to_leader - self.init_angle_to_leader_buf[:,self.rl_agent_id,:])

        is_not_following= (angle_to_leader_diff > self.reward_cfg.delta.leader_angle)

        leader_follower_reward[is_not_following] = -self.reward_cfg.weights.leader_angle

        return leader_follower_reward
    
    def _reward_leader_distance(self):

        leader_distance_reward = torch.zeros((self.num_envs, self.num_rl_agents,1), device=gs.device, dtype=gs.tc_float)

        leader_pos = self.rover_mngr.get_rovers_pos(to_tensor=True, mode='3d')[:,self.env_cfg.entities.rovers.leader_id,:]

        distance_2_leader_not_norm = self._get_rover_2_feature_distance(leader_pos, mode='2d')[:,self.rl_agent_id,:]
        
        distance_2_leader = distance_2_leader_not_norm/self.init_distance_to_leader_buf[:,self.rl_agent_id,:]

        is_far = (distance_2_leader > self.reward_cfg.distances.leader_far)
        is_near = (distance_2_leader < self.reward_cfg.distances.leader_near)
        is_in_threshold = (distance_2_leader <= self.reward_cfg.distances.leader_near) & (distance_2_leader >= self.reward_cfg.distances.leader_near)

        leader_distance_reward[is_far] = -self.reward_cfg.weights.leader_far_near
        leader_distance_reward[is_near] = -self.reward_cfg.weights.leader_far_near
        leader_distance_reward[is_in_threshold] = self.reward_cfg.weights.leader_threshold

        return leader_distance_reward

    def _reward_smooth_navigation(self):
        smooth_navigation_reward = torch.zeros((self.num_envs, self.num_rl_agents,1), device=gs.device, dtype=gs.tc_float)

        # smooth_navigation_reward[:,self.rl_agent_id,:] = -self.reward_cfg.weights.smooth_nav*torch.sum(torch.abs(self.current_actions - self.prev_actions), dim=-1, keepdim=True)
        smooth_navigation_reward[:,self.rl_term_accessor_id,:] = -self.reward_cfg.weights.smooth_nav*torch.linalg.norm(self.current_actions[:,self.rl_agent_id,:] - self.prev_actions[:,self.rl_agent_id,:] , dim=-1, keepdim=True)

        return smooth_navigation_reward

