import genesis as gs
import math
import torch
import numpy as np
import gstaichi as ti
from types import SimpleNamespace as SN

from env.gs_base_env import GS_BaseEnv
from env.ClothTransportContinuousActions.rover_manager import RoverManager, ROVER, ROVER_BASE
from env.ClothTransportContinuousActions.cloth_manager import ClothManager
from lib.trackers import TrajectoryRecorder
from lib.constants import WARNING_STR

from lib.registry import ENVS_REGISTRY

import time

@ti.data_oriented
@ENVS_REGISTRY.register("ClothTransportContinuousActionsEnv")
class ClothTransportEnv(GS_BaseEnv):
    GOAL_RADIUS=0.1 #in cm
    MIN_DISTANCE_BETWEEN_GOAL_AND_OBSTACLE = 1.0  # distance to be apart from obstacle
    MIN_DISTANCE_BETWEEN_OBSTACLES = 0.3 #in meters
    OBSTACLE_HEIGHT = 1.5
    OBSTACLE_Z_INIT_VALUE = OBSTACLE_HEIGHT/2 #if obstacles not initialized at minimum this height objects bounce and go away
    MIN_OBSTACLE_RADIUS = 0.2 
    MAX_OBSTACLE_RADIUS = 0.4
    COLLISION_THRESHOLD = 0.007 # distance between geometries to consider a collision, in meters. This is used when not using the collision detection implemented in Genesis, which is less accurate but faster. If using the collision detection implemented in Genesis, this threshold is not used and the collision is determined by the contact points between geometries.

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
            ),
            show_viewer= self.env_cfg.show_viewer,
        )
        
        self.camera = None
        self._add_camera()
        self._add_scene_entities()

        self.num_agents = self.rover_mngr.get_rovers_num() # get number of rovers, they might have changed when creating the rover manager due to the cloth size

        self._set_env_info()

        if self.mode == 'eval':
            self.trajectory_recorder = TrajectoryRecorder(num_rovers=self.num_agents,
                                                          logger=self.logger,
                                                          record_dims=2, 
                                                          save_path=self.log_path)

        self._resample_obstacles(torch.arange(self.num_envs,device=gs.device), init=True)        
        self._add_obstacle_entities()
        
        self.scene.build(n_envs=self.num_envs) #env_spacing=(5,5)

        self.target_pos = torch.zeros((self.num_envs, 3), device=gs.device, dtype=gs.tc_float).contiguous()
        self.GOAL_RADII = torch.full((self.num_envs,1),self.GOAL_RADIUS,device=gs.device,dtype=gs.tc_float)

        self.extras = SN()

        # initialize buffers
        self.init_goal_distance_buf = torch.zeros((self.num_envs,self.num_agents,1), device=gs.device, dtype=gs.tc_float)
        self.init_obstacles_distance_buf = torch.zeros((self.num_envs, self.num_agents, self.num_obstacles), device=gs.device, dtype=gs.tc_float)
        self.previous_goal_distance = torch.zeros((self.num_envs,self.num_agents,1), device=gs.device, dtype=gs.tc_float)
        
        self.episode_length_buf = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_int)
        self.episode_return = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_float)
        self.episode_return_per_agent = torch.zeros((self.num_envs,self.num_rl_agents,1), device=gs.device, dtype=gs.tc_float)

        self.reward_functions,  self.episode_sums = dict(), dict()
        # Buffers to keep track of previous and current actions for reward calculations, initialized to zeros at the start of each episode
        self.prev_actions = None
        self.current_actions = None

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
        
        self._pre_run_setup()
        self.reset()

     
    def _pre_run_setup(self):

        #Function to wait for the objects to follow the physics and settle down before the simulation starts
        if self.entities_cfg.cloth.visualize:  
            self.cloth.get_cloth_closest_particle_to_robot_sphere(self.rover_mngr)
            self.cloth.fix_cloth_particles(rover_mngr=self.rover_mngr)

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

        ratio = getattr(self.env_cfg.env, ratio_attr)

        X_BOUNDARY = 1 * ratio 
        Y_BOUNDARY = 1 * ratio           
        self.env_bounds = [-X_BOUNDARY, X_BOUNDARY, -Y_BOUNDARY, Y_BOUNDARY]
        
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
        self.info.num_obstacles = self.num_obstacles
        self.info.obstacles_radius_range = self.env_obstacle_radius_range
        self.info.num_agents = self.num_agents
        self.info.dt = self.dt
        self.info.num_envs = self.num_envs
        self.info.num_rl_agents = self.num_rl_agents
        self.info.max_episode_length = self.max_episode_length
    
    def reset(self):
        self._reset_idx(torch.arange(self.num_envs, device=gs.device))
        if self.mode == 'eval':
            self.trajectory_recorder.clear_data()
            self.trajectory_recorder.set_goal_position(self.target_pos[..., :2])
            self.trajectory_recorder.set_obstacles(obstacle_pos=self.obstacle_pos[...,:2],obstacle_radii=self.obstacle_radii)
            self.trajectory_recorder.record_step(current_rover_positions=self.rover_mngr.get_rovers_pos(to_tensor=True, mode='2d'))
        return self._get_states().squeeze(1) #Fix to have n_envs, states, given that we are currenlty training only 1 agent at a time #TODO: Fix this when using several agents in the same environment

    def _reset_idx(self, envs_idx):
        if len(envs_idx) == 0:
            return
        self.rover_mngr.reset_rovers(envs_idx)
        if self.entities_cfg.cloth.visualize:
            self.cloth.update_motion(rover_mngr=self.rover_mngr,envs_idx=envs_idx)

        self._resample_obstacles(envs_idx)
        self._resample_target(envs_idx)
        self._reposition_obstacle_entities(envs_idx)
        self.init_goal_distance_buf[envs_idx] = self._get_rover_2_feature_distance(self.target_pos,env_idx=envs_idx, mode='2d')
        self.previous_goal_distance[envs_idx] = self._get_rover_2_feature_distance(self.target_pos,env_idx=envs_idx, mode='2d')
        self.init_obstacles_distance_buf[envs_idx] = self._get_rover_2_feature_distance(self.obstacle_pos, mode='2d',use_radii=True, radii=self.obstacle_radii,use_only_feature_radii=False, env_idx=envs_idx)#self._get_rover_2_feature_distance(self.obstacle_pos, mode='2d',use_radii=True, radii=self.obstacle_radii,use_only_feature_radii=True, env_idx=envs_idx)
        
        self.episode_length_buf[envs_idx] = 0     

        self.extras.episode = SN()

        for reward_type in self.reward_cfg.type:
            setattr(self.extras.episode, reward_type, (torch.mean(self.episode_sums[reward_type][envs_idx]).item()))
            self.episode_sums[reward_type][envs_idx] = 0.0

        self.extras.episode.env_return = (torch.mean(self.episode_return[envs_idx]).item())

        self.episode_return[envs_idx] = 0
        self.episode_return_per_agent[envs_idx] = 0

        self.prev_actions = torch.zeros((self.num_envs, self.num_rl_agents, self.num_actions), device=self.device, dtype=gs.tc_float)
        self.current_actions = torch.zeros((self.num_envs, self.num_rl_agents, self.num_actions), device=self.device, dtype=gs.tc_float)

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


    def step(self, actions):

        total_reward = torch.zeros_like(self.episode_return_per_agent) # N_envs x N_agents
        reset_envs_idx = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        active_envs_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        current_reset_idx = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # envs_states = torch.zeros((self.num_envs,self.num_agents,self.num_states), dtype=gs.tc_float, device=self.device)  #TODO: maybe fix this for non rl agents
        envs_states = torch.zeros((self.num_envs,self.num_rl_agents,self.num_states), dtype=gs.tc_float, device=self.device)

        actions = ROVER_BASE.normalize_action_range(actions)

        self.current_actions[:,self.rl_agent_id, :] = actions.clone().unsqueeze(1)[...,:]  #TODO: Fix this when using several rl agents in the same environment

        rovers_vel = self._get_all_rovers_vel(actions)
        self.rover_mngr.update_vel(rovers_vel) 
        
        K = self.rl_cfg.skipping_frames if self.rl_cfg.frame_skipping else 1

        for _ in range(K):

            self.episode_length_buf[~current_reset_idx] += 1

            self._update_target_position()

            if self.entities_cfg.cloth.visualize:
                self.cloth.update_motion(rover_mngr=self.rover_mngr)

            if self.entities_cfg.camera.record:
                for i in range(len(self.entities_cfg.camera.pos)):
                    self.camera[i].render()

            self.scene.step()

            self._step_computation()
            
            rewards = self._rewards()
            collision_envs_idx = self._check_collisions()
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

        if self.mode == 'eval':
            # self.trajectory_recorder.record_step(current_rover_positions=self.rover_mngr.get_rovers_pos(to_tensor=True, mode='2d'), goal_pos=self.target_pos[...,:2])
            self.trajectory_recorder.record_step(current_rover_positions=self.rover_mngr.get_rovers_pos(to_tensor=True, mode='2d'))

        self._reset_idx(reset_envs_idx.nonzero(as_tuple=False).reshape(-1))

        self.prev_actions[:,self.rl_agent_id, :] = actions.clone().unsqueeze(1)[...,:] #TODO: Fix this when using several rl agents in the same environment

        return envs_states.squeeze(1), total_reward.squeeze(-1), reset_envs_idx, self.extras #Fix to have n_envs, states, given that we are currenlty training only 1 agent at a time #TODO: Fix this when using several agents in the same environment
    
    def _get_all_rovers_vel(self,actions):
        '''
        This function combines the actions of the rl rovers and the non rl rovers
        '''
        #TODO: FIX This when non rl agents are added and when more RL agents are added
        vels = torch.zeros((self.num_envs,self.num_agents,2), device=self.device)
        actions = actions.unsqueeze(1)
        # actions = actions.expand(-1, self.num_rl_agents,-1)
        vels[:,self.rl_agent_id,:] = actions[...,:]
        return vels
    
    def set_non_rl_rovers_vel(self,vel):
        #TODO: This function should store the commands of the control for non rl rovers
        pass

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

        self.cloth = ClothManager(self.scene, self.entities_cfg, self.num_envs, position=(0,0), display=self.entities_cfg.cloth.visualize)
        self.rover_mngr = RoverManager(self.scene, self.cloth.info, self.logger, num_rovers=self.num_agents, num_envs=self.num_envs, comm_radius=self.rl_cfg.communication_radius)
        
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
        
        if init:
            if not self.obstacles_enabled:
                self.obstacle_radii = torch.empty((self.num_envs, self.num_obstacles), device=gs.device, dtype=gs.tc_float)
                self.obstacle_pos = torch.empty((self.num_envs, self.num_obstacles, 3), device=gs.device, dtype=gs.tc_float)
                return
                 
            min_obs_r, max_obs_r = self.env_obstacle_radius_range
            rand_range = max_obs_r - min_obs_r
            self.obstacle_radii = (torch.rand(1, self.num_obstacles, device=gs.device, dtype=gs.tc_float) * rand_range + min_obs_r).repeat(self.num_envs,1).contiguous()
            self.obstacle_pos = torch.zeros((self.num_envs, self.num_obstacles, 3), device=gs.device, dtype=gs.tc_float).contiguous() 
        
        if not self.obstacles_enabled:
            return

        out_min, out_max = self.env_bounds[0], self.env_bounds[1] # Assuming square area for simplicity

        H_x = (self.cloth.info.scaled_dim[0] / 2) + ROVER_BASE.OBSTACLE_KEEP_OUT_RADIUS
        H_y = (self.cloth.info.scaled_dim[1] / 2) + ROVER_BASE.OBSTACLE_KEEP_OUT_RADIUS

        in_min_x, in_max_x, in_min_y, in_max_y = -H_x, H_x, -H_y, H_y

        if (self.MAX_OBSTACLE_RADIUS*2) + self.MIN_DISTANCE_BETWEEN_OBSTACLES + in_max_x > out_max:
            out_min = ((self.MAX_OBSTACLE_RADIUS*2) + self.MIN_DISTANCE_BETWEEN_OBSTACLES + in_max_x)*-1
            out_max = (self.MAX_OBSTACLE_RADIUS*2) + self.MIN_DISTANCE_BETWEEN_OBSTACLES + in_max_x

        placed_count = torch.zeros(envs_ids.numel(), dtype=torch.long, device=gs.device)
        needs_placement = torch.ones(envs_ids.numel(), dtype=torch.bool, device=gs.device)
        
        max_attempts = self.num_obstacles * 100 
        attempt_count = 0

        while torch.any(needs_placement) and attempt_count < max_attempts:
            attempt_count += 1
            
            local_indices_to_fill = needs_placement.nonzero(as_tuple=True)[0]
            num_candidates = local_indices_to_fill.numel()
            
            if num_candidates == 0:
                break

            global_indices_to_fill = envs_ids[local_indices_to_fill]

            candidate_pos = torch.rand((num_candidates, 2), device=gs.device) * (out_max - out_min) + out_min
            candidate_pos = torch.cat([candidate_pos, torch.ones((num_candidates, 1), device=gs.device)*self.OBSTACLE_Z_INIT_VALUE], dim=1)

            #This takes into account the distance between the obstacles and the robot
            out_of_inner = ~((candidate_pos[:, 0] >= in_min_x) & (candidate_pos[:, 0] <= in_max_x) & 
                            (candidate_pos[:, 1] >= in_min_y) & (candidate_pos[:, 1] <= in_max_y))
            
            target_obs_idx = placed_count[local_indices_to_fill]
            candidate_radii = self.obstacle_radii[global_indices_to_fill, target_obs_idx] # Shape [num_candidates]
            
            current_obs_pos = self.obstacle_pos[global_indices_to_fill]
            current_obs_radii = self.obstacle_radii[global_indices_to_fill]
            
            # Required separation: (obs_radius + candidate_radius)^2
            # current_obs_radii: [num_candidates, num_obstacles]
            # candidate_radii.unsqueeze(1): [num_candidates, 1]
            candidate_pos_obs_dim = candidate_pos.unsqueeze(1).repeat(1,self.num_obstacles,1)

            min_dist_sq_obs = (current_obs_radii + candidate_radii.unsqueeze(1))**2 
            distance_sq_obs = torch.sum((current_obs_pos - candidate_pos_obs_dim)**2, dim=-1)
            
            collides_obstacle = torch.any(distance_sq_obs < min_dist_sq_obs, dim=1)
            
            collides_final = ~out_of_inner | collides_obstacle 
        
            safe_candidate_indices = (~collides_final).nonzero(as_tuple=True)[0]
            
            if safe_candidate_indices.numel() > 0:
                succeeded_global_indices = global_indices_to_fill[safe_candidate_indices]
                succeeded_local_indices = local_indices_to_fill[safe_candidate_indices]
                succeeded_obs_indices = target_obs_idx[safe_candidate_indices]

                self.obstacle_pos[succeeded_global_indices, succeeded_obs_indices] = candidate_pos[safe_candidate_indices]
                placed_count[succeeded_local_indices] += 1
                
                # Check if an environment is now full
                is_full = placed_count >= self.num_obstacles
                needs_placement[is_full] = False

        if torch.any(needs_placement):
            self.logger.warning(f"{WARNING_STR}: Could only place {placed_count.min().item()} out of {self.num_obstacles} obstacles in some environments after {max_attempts} attempts.")
 
        # self.obstacle_pos[1,0] = torch.tensor((-3,H_y-ROVER_BASE.OBSTACLE_KEEP_OUT_RADIUS, self.OBSTACLE_Z_INIT_VALUE), device=self.device)     
        # self.obstacle_pos[0,0] = torch.tensor((3,H_y-ROVER_BASE.OBSTACLE_KEEP_OUT_RADIUS, self.OBSTACLE_Z_INIT_VALUE), device=self.device)     


    def _reposition_obstacle_entities(self, envs_idx=None):
        if not self.obstacles_enabled:
            return
        envs_idx = self.num_envs if envs_idx == None else envs_idx
        obstacles_pose = self.obstacle_pos[envs_idx]
        for i in range(self.num_obstacles):
            self.obstacles[i].set_pos(obstacles_pose[:,i,:], envs_idx=envs_idx, zero_velocity=True)



    def _resample_target(self, envs_idx):        
        out_min, out_max = self.env_bounds[0], self.env_bounds[1] # Assuming square area for simplicity

        H_x = (self.cloth.info.scaled_dim[0] / 2) + ROVER_BASE.MIN_TARGET_PROXIMITY
        H_y = (self.cloth.info.scaled_dim[1] / 2) + ROVER_BASE.MIN_TARGET_PROXIMITY

        in_min_x, in_max_x, in_min_y, in_max_y = -H_x, H_x, -H_y, H_y

        if (self.MAX_OBSTACLE_RADIUS*2)+self.MIN_DISTANCE_BETWEEN_OBSTACLES + self.MIN_DISTANCE_BETWEEN_GOAL_AND_OBSTACLE + in_max_x > out_max:
            out_min = ((self.MAX_OBSTACLE_RADIUS*2)+self.MIN_DISTANCE_BETWEEN_OBSTACLES + self.MIN_DISTANCE_BETWEEN_GOAL_AND_OBSTACLE + in_max_x)*-1
            out_max = (self.MAX_OBSTACLE_RADIUS*2)+self.MIN_DISTANCE_BETWEEN_OBSTACLES + self.MIN_DISTANCE_BETWEEN_GOAL_AND_OBSTACLE + in_max_x

        needs_goal = torch.ones(envs_idx.numel(), dtype=torch.bool, device=gs.device)

        max_attempts = 1000 
        attempt_count = 0

        while torch.any(needs_goal) and attempt_count < max_attempts:
            attempt_count += 1
            sub_indices_to_fill = needs_goal.nonzero(as_tuple=True)[0]
            num_candidates = sub_indices_to_fill.numel()
            
            if num_candidates == 0:
                break
                
            # Get the global indices corresponding to the candidates
            global_indices_to_fill = envs_idx[sub_indices_to_fill]
            
            candidate_pos = torch.rand((num_candidates, 2), device=gs.device) * (out_max - out_min) + out_min
            candidate_pos = torch.cat([candidate_pos, torch.ones((num_candidates, 1), device=gs.device)], dim=1)

            out_of_inner = ~((candidate_pos[:, 0] >= in_min_x) & (candidate_pos[:, 0] <= in_max_x) & 
                            (candidate_pos[:, 1] >= in_min_y) & (candidate_pos[:, 1] <= in_max_y))

            #Slicing the relevant robot/obstacle data using the global indices
            current_obs_pos = self.obstacle_pos[global_indices_to_fill] 
            current_obs_radii = self.obstacle_radii[global_indices_to_fill] 

            candidate_pos_obs_dim = candidate_pos.unsqueeze(1).repeat(1,self.num_obstacles,1)
            
            # --- Check Obstacles ---
            min_dist_sq_obs = (current_obs_radii + self.MIN_DISTANCE_BETWEEN_GOAL_AND_OBSTACLE)**2
            distance_sq_obs = torch.sum((current_obs_pos - candidate_pos_obs_dim)**2, dim=-1)
            collides_obstacle = torch.any(distance_sq_obs < min_dist_sq_obs, dim=1)
            
            # C. Combined Check and Placement
            collides_final = ~out_of_inner | collides_obstacle 
            
            # Indices in the candidate batch that ARE SAFE
            safe_candidates_indices = (~collides_final).nonzero(as_tuple=True)[0]
            
            if safe_candidates_indices.numel() > 0:
                # Get the indices *in the global batch* that succeeded
                succeeded_global_indices = global_indices_to_fill[safe_candidates_indices]
                
                # Place the safe goal positions into the final output tensor
                self.target_pos[succeeded_global_indices] = candidate_pos[safe_candidates_indices].squeeze(1)
                
                # Mark these environments as done in the local tracking tensor
                # We use the local index mapping: needs_goal[sub_indices_to_fill[safe_candidates_indices]]
                succeeded_local_indices = sub_indices_to_fill[safe_candidates_indices]
                needs_goal[succeeded_local_indices] = False
                
        # Check for failure
        if torch.any(needs_goal):
            failed_local_indices = needs_goal.nonzero(as_tuple=True)[0]
            failed_global_indices = envs_idx[failed_local_indices].tolist()
            self.logger.warning(f"{WARNING_STR}: Failed to place new goals in environments: {failed_global_indices} after {max_attempts} attempts.")

        # self.target_pos[0,0] = 3
        # self.target_pos[0,1] = 1.31 #1.31 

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
    
    # def _get_rover_2_feature_distance2(self, feature_pos, radii=0, use_radii=False, mode='3d', env_idx=None, use_only_feature_radii=False): #get distance to obstacles or target
    #     rover_pos = self.rover_mngr.get_rovers_pos(to_tensor=True, mode=mode).contiguous()

    #     if feature_pos.dim() == 2:
    #         feature_pos = feature_pos.unsqueeze(1)

    #     if mode == '2d':
    #         # Slicing a [E, R, 2] y [E, N, 2]
    #         feature_pos = feature_pos[..., :2].contiguous()
        
    #     num_features = feature_pos.shape[1]
        
    #     # Preparamos el tensor de salida directamente en la GPU
    #     distances = torch.empty((self.num_envs, self.num_agents, num_features), 
    #                             device=self.device, dtype=torch.float32).contiguous()

    #     # Invocamos el kernel (definido en el paso anterior)
    #     # Taichi detecta automáticamente los punteros de PyTorch
    #     self.compute_distances_kernel(
    #         rover_pos, 
    #         feature_pos, 
    #         radii,
    #         self.rover_mngr.ROVERS_RADII,
    #         distances,
    #         use_radii,
    #         use_only_feature_radii, # use_only_feature_radii
    #         True if mode == '2d' else False
    #     )

    #     if env_idx != None:
    #         distances = distances[env_idx]

    #     return distances
    
    # @ti.kernel
    # def compute_distances_kernel(self,
    #     rover_pos: ti.types.ndarray(), 
    #     feature_pos: ti.types.ndarray(), 
    #     radii: ti.types.ndarray(),
    #     rover_radii: ti.types.ndarray(),
    #     distances: ti.types.ndarray(),
    #     use_radii: ti.template(),
    #     use_only_feature_radii: ti.template(),
    #     is_2d: ti.template()
    # ):
    #     # E: Entornos, A: Agentes, F: Features (Obstáculos/Objetivos)
    #     for e, a, f in distances:
    #         d_sq = 0.0
    #         dims = 2 if is_2d else 3
            
    #         # Cálculo de distancia Euclidiana sin crear tensores intermedios
    #         for d in range(dims):
    #             diff = rover_pos[e, a, d] - feature_pos[e, f, d]
    #             d_sq += diff * diff
            
    #         dist = ti.sqrt(d_sq)
            
    #         if use_radii:
    #             r_total = radii[e, f]
    #             if not use_only_feature_radii:
    #                 r_total += rover_radii[e, a, 0]
    #             dist -= r_total
                
    #         distances[e, a, f] = dist
    
    def _get_angle_to_feature(self, feature_pos): 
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
    
        return relative_angle


    def _check_collisions(self):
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

        return torch.any(collision_mask,dim=-1)

    def _get_states(self):
        '''
            x = [vel, goal(distance, angle), obstacles(distance,angle, detected)]
        '''
        # vel (x,y,w)
        rovers_vel = self.rover_mngr.get_rovers_vel(to_tensor=True, mode='2d')[:,self.rl_agent_id,:]

        # goal (distance, angle)
        target_distance = self._temp_target_distance.clone()[:,self.rl_agent_id,:] #self._get_rover_2_feature_distance(self.target_pos, mode='2d')[:,self.rl_agent_id,:]
        target_distance = torch.clamp(target_distance / self.init_goal_distance_buf[:,self.rl_agent_id,:], 0.0, 1.0)
        target_angle = self._get_angle_to_feature(self.target_pos)[:,self.rl_agent_id,:]/torch.pi  # normalized angle [-1, 1]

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


   
        states =torch.cat((rovers_vel,
                           target_distance,
                           target_angle,
                           obstacle_distance,
                           obstacle_angle,
                           obstacle_detected),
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
        
    def _at_target(self):
        target_distance = self._temp_target_distance.clone() #self._get_rover_2_feature_distance(self.target_pos, mode='2d')

        target_distance_idx = (self.reward_cfg.distances.goal < target_distance)
        target_reached_idx = (target_distance < self.reward_cfg.distances.goal)
        target_reached_envs_idx = torch.any(torch.any(target_reached_idx,dim=-1),dim=-1)

        return target_distance, target_distance_idx, target_reached_idx, target_reached_envs_idx

    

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
            # obstacles_distances =  self._temp_obstacles_distance.clone()[:,self.rl_agent_id,:] #self._get_rover_2_feature_distance(self.obstacle_pos, mode='2d',use_radii=True, radii=self.obstacle_radii,use_only_feature_radii=True)[:,self.rl_agent_id,:] 
            # _, obstacles_min_distances_idx = torch.min(obstacles_distances, dim=2, keepdim=True)
  
            # obstacle_distance = torch.gather(input=obstacles_distances, dim=2, index=obstacles_min_distances_idx)

            # obstacle_in_obs_distance_idx = (obstacle_distance  <= self.reward_cfg.distances.obs) & (obstacle_distance > self.reward_cfg.distances.safe)

            # reward_in_obs_distance = -self.reward_cfg.weights.obs*torch.exp(-(obstacle_distance -self.reward_cfg.distances.safe)/self.reward_cfg.zeta.obs)

            # obstacle_in_safe_distance_idx = (obstacle_distance  <= self.reward_cfg.distances.safe)

            # obstacle_reward[obstacle_in_obs_distance_idx] = reward_in_obs_distance[obstacle_in_obs_distance_idx]
            # obstacle_reward[obstacle_in_safe_distance_idx] = self.reward_cfg.weights.obs

            obstacles_distances =  self._temp_obstacles_distance.clone()[:,self.rl_agent_id,:] #self._get_rover_2_feature_distance(self.obstacle_pos, mode='2d',use_radii=True, radii=self.obstacle_radii,use_only_feature_radii=True)[:,self.rl_agent_id,:] 
            _, obstacles_min_distances_idx = torch.min(obstacles_distances, dim=-1, keepdim=True)
  
            obstacle_distance = torch.gather(input=obstacles_distances, dim=-1, index=obstacles_min_distances_idx)

            is_within_obs = (obstacle_distance  <= self.reward_cfg.distances.obs)

            is_unsafe = (obstacle_distance  <= self.reward_cfg.distances.safe) & is_within_obs

            upper_bound = self.reward_cfg.distances.safe * self.reward_cfg.weights.obs_radius_factor
            is_near = (obstacle_distance  <= upper_bound) & (obstacle_distance > self.reward_cfg.distances.safe) & is_within_obs

            obstacle_reward[is_unsafe] = -self.reward_cfg.weights.obs_crash
            obstacle_reward[is_near] = -self.reward_cfg.weights.obs_near

        return obstacle_reward

    def _reward_target(self):
        target_reward = torch.zeros((self.num_envs, self.num_rl_agents,1), device=gs.device, dtype=gs.tc_float)

        target_distance, _, target_reached_idx, _ = self._at_target()

        # target_in_distance_idx = (target_distance <= self.init_goal_distance_buf)
        
        # target_distance[target_in_distance_idx] /= self.init_goal_distance_buf[target_in_distance_idx]
        # target_distance[~target_in_distance_idx] = 1.0 

        diff_distance = self.previous_goal_distance[:,self.rl_agent_id,:] - target_distance[:,self.rl_agent_id,:] 

        reward_in_target_distance = self.reward_cfg.weights.goal*diff_distance

        target_reward[~target_reached_idx[:,self.rl_agent_id,:]] = reward_in_target_distance[~target_reached_idx[:,self.rl_agent_id,:]]
        target_reward[~target_reached_idx[:,self.rl_agent_id,:]] -= self.reward_cfg.weights.time_penalty
        target_reward[target_reached_idx[:,self.rl_agent_id,:]] = self.reward_cfg.weights.reach_goal

        self.previous_goal_distance  = target_distance.clone()

        return target_reward

    
    def _reward_neighbor_collision(self):
        neighbor_collision_reward = torch.zeros((self.num_envs, self.num_rl_agents,1), device=gs.device, dtype=gs.tc_float)
        rovers_distances = self.rover_mngr.get_rover_2_rover_distance(mode='2d')
        rovers_min_distances, _ = torch.min(rovers_distances, dim=2)

        rover_in_safe_distance_idx = ( rovers_min_distances <= self.reward_cfg.distances.safe)
        rover_in_safe_distance_idx = rover_in_safe_distance_idx.unsqueeze(2)
        neighbor_collision_reward[rover_in_safe_distance_idx] = -self.reward_cfg.weights.neigh_collision

        return neighbor_collision_reward

    def _reward_neighbor_formation(self):
        pass
        # neighbor_formation_reward = torch.zeros((self.num_envs, self.num_rl_agents,1), device=gs.device, dtype=gs.tc_float)

        # rovers_distances = self.rover_mngr.get_rover_2_rover_distance(mode='2d')

        # ovlp_idx = (rovers_distances < self.reward_ovlp_distance) & (rovers_distances > self.reward_cfg.distances.safe)
        # ovlp_idx = torch.any(ovlp_idx, dim=-1, keepdim=True)

        # ovstrch_idx = (self.reward_ovstrch_distance < rovers_distances)
        # ovstrch_idx = torch.any(ovstrch_idx, dim=-1, keepdim=True)

        # neighbor_formation_reward[ovlp_idx] = self.reward_cfg.weights.ovlp
        # neighbor_formation_reward[ovstrch_idx] = self.reward_cfg.weights.ovstrch

        # return neighbor_formation_reward

    def _reward_smooth_navigation(self):
        smooth_navigation_reward = torch.zeros((self.num_envs, self.num_rl_agents,1), device=gs.device, dtype=gs.tc_float)

        # smooth_navigation_reward[:,self.rl_agent_id,:] = -self.reward_cfg.weights.smooth_nav*torch.sum(torch.abs(self.current_actions - self.prev_actions), dim=-1, keepdim=True)
        smooth_navigation_reward[:,self.rl_agent_id,:] = -self.reward_cfg.weights.smooth_nav*torch.linalg.norm(self.current_actions - self.prev_actions, dim=-1, keepdim=True)

        return smooth_navigation_reward

