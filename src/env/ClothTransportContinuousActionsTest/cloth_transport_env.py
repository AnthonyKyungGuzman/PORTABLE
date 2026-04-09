import genesis as gs
import math
import torch
import numpy as np

from types import SimpleNamespace as SN

from env.gs_base_env import GS_BaseEnv
from env.ClothTransportContinuousActionsTest.rover_manager import RoverManager, ROVER, ROVER_BASE
from env.ClothTransportContinuousActionsTest.cloth_manager import ClothManager
from env.ClothTransportContinuousActionsTest.obstacles import ObstacleManager, ObstaclesConfig, BoxObstaclesConfig, CylinderObstaclesConfig
from env.ClothTransportContinuousActionsTest.path_tracker import TrajectoryTracker
from lib.trackers import TrajectoryRecorder
from lib.constants import WARNING_STR

from lib.registry import ENVS_REGISTRY

import time

@ENVS_REGISTRY.register("ClothTransportContinuousActionsEnvTest")
class ClothTransportEnv(GS_BaseEnv):
    GOAL_RADIUS=0.3 #in cm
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

    
            # self.trajectory_recorder = TrajectoryRecorder(num_rovers=self.num_agents,
            #                                               logger=self.logger,
            #                                               record_dims=2, 
            #                                               save_path=self.log_path)
            
        self.target_pos = torch.zeros((self.num_envs, 3), device=gs.device, dtype=gs.tc_float).contiguous()

        cfg = ObstaclesConfig(
            boxes     = BoxObstaclesConfig(num=2),
            cylinders = CylinderObstaclesConfig(num=14),
        )
       
        self.obs_mngr = ObstacleManager(cfg, num_envs=self.num_envs, rover_mngr=self.rover_mngr)
        self.num_obstacles = self.obs_mngr.cfg.num

        if self.mode == 'eval':
            self.path_tracker = TrajectoryTracker(
                        num_envs     = self.num_envs,
                        num_rovers   = self.num_agents,
                        box_cfg      = self.obs_mngr.cfg.boxes,      # passes cfg for drawing shapes
                        cylinder_cfg = self.obs_mngr.cfg.cylinders,
                        save_path    = self.log_path
            )

        self._set_env_info()

        self._resample_obstacles(torch.arange(self.num_envs,device=gs.device), init=True)     

        self._resample_target(torch.arange(self.num_envs,device=gs.device))

        self._add_obstacle_entities()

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

        self.init_formation_center_distance_buf = torch.zeros((self.num_envs,self.num_agents,1), device=gs.device, dtype=gs.tc_float)
        self.init_distance_to_leader_buf = torch.zeros((self.num_envs,self.num_agents,1), device=gs.device, dtype=gs.tc_float)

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
            self._temp_obstacles_distance = self.obs_mngr.get_distances(mode='2d',use_radii=True) #  self._get_rover_2_feature_distance(self.obstacle_pos, mode='2d',use_radii=True, radii=self.obstacle_radii, use_only_feature_radii=False)
        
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
              
        path_map = {
            True:  self.params.paths.evaluation,
            False: self.params.paths.training
        }

        self.log_path = path_map.get(self.params.eval)

    def _set_env_info(self):
        self.info = SN() # to store env info
        self.info.num_obstacles = self.num_obstacles
        self.info.num_agents = self.num_agents
        self.info.dt = self.dt
        self.info.num_envs = self.num_envs
        self.info.num_rl_agents = self.num_rl_agents
        self.info.max_episode_length = self.max_episode_length

   
   
    def reset(self):
        self._reset_idx(torch.arange(self.num_envs, device=gs.device))
        if self.mode == 'eval':
            self.path_tracker.reset()
            self.path_tracker.record(
                rover_positions= self.rover_mngr.get_rovers_pos(to_tensor=True),
                box_positions = self.obs_mngr.box_mngr.get_positions(),
                cylinder_positions=self.obs_mngr.cyl_mngr.get_positions(),
                goal_positions=self.target_pos
            )
            # self.trajectory_recorder.clear_data()
            # self.trajectory_recorder.set_goal_position(self.target_pos[..., :2])

            # # self.trajectory_recorder.set_obstacles(obstacle_pos=self.obstacle_pos[...,:2],obstacle_radii=self.obstacle_radii)

            # self.trajectory_recorder.record_step(current_rover_positions=self.rover_mngr.get_rovers_pos(to_tensor=True, mode='2d'))
        if self.num_rl_agents > 0:
            return self._get_states().reshape(self.num_envs*self.num_rl_agents, self.num_states)
        

    def _reset_idx(self, envs_idx):
        if len(envs_idx) == 0:
            return
        
        self._resample_obstacles(envs_idx)
        self._resample_target(envs_idx)
        

        self.rover_mngr.reset_rovers(envs_idx, self.target_pos.clone()[envs_idx])

        if self.entities_cfg.cloth.visualize:
            self.cloth.update_motion(rover_mngr=self.rover_mngr,envs_idx=envs_idx)

        self.init_goal_distance_buf[envs_idx] = self._get_rover_2_feature_distance(self.target_pos,env_idx=envs_idx, mode='2d')
        self.init_obstacles_distance_buf[envs_idx] = self.obs_mngr.get_distances(mode='2d',use_radii=True, env_idx=envs_idx) # selff._get_rover_2_feature_distance(self.obstacle_pos, mode='2d',use_radii=True, radii=self.obstacle_radii,use_only_feature_radii=False, env_idx=envs_idx)#self._get_rover_2_feature_distance(self.obstacle_pos, mode='2d',use_radii=True, radii=self.obstacle_radii,use_only_feature_radii=True, env_idx=envs_idx)
        
        self.init_formation_center_distance_buf[envs_idx] = self._get_rover_2_feature_distance(self.rover_mngr.get_rovers_formation_center(), mode='2d', env_idx=envs_idx)

        leader_pos = self.rover_mngr.get_rovers_pos(to_tensor=True, mode='3d')[:,self.env_cfg.entities.rovers.leader_id,:]
        self.init_distance_to_leader_buf[envs_idx] = self._get_rover_2_feature_distance(leader_pos, mode='2d', env_idx=envs_idx)

        self._temp_target_distance[envs_idx] = self._get_rover_2_feature_distance(self.target_pos, mode='2d',env_idx=envs_idx) 
        

      

    def step(self, actions):

        reset_envs_idx = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        active_envs_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        current_reset_idx = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        envs_states = torch.zeros((self.num_envs,self.num_rl_agents,self.num_states), dtype=gs.tc_float, device=self.device)

        actions = ROVER_BASE.normalize_action_range(actions)

        actions = actions.reshape(self.num_envs,self.num_rl_agents,self.num_actions)

        K = self.rl_cfg.skipping_frames if self.rl_cfg.frame_skipping else 1

        for _ in range(K):

            rovers_vel = self._get_all_rovers_vel(actions)
            self.rover_mngr.update_vel(rovers_vel)

            self._update_target_position()

            if self.entities_cfg.cloth.visualize:
                self.cloth.update_motion(rover_mngr=self.rover_mngr)

            if self.entities_cfg.camera.record:
                for i in range(len(self.entities_cfg.camera.pos)):
                    self.camera[i].render()

            self.scene.step()

            self._step_computation()
            
            collision_envs_idx = self._check_collisions()
            
            _,_,_, dones_envs_idx = self._at_target()

            envs_states[active_envs_mask] = self._get_states()[active_envs_mask]
         
            current_reset_idx = collision_envs_idx | dones_envs_idx 
                
            reset_envs_idx = reset_envs_idx | current_reset_idx

            active_envs_mask = active_envs_mask & (~current_reset_idx)
            
            if torch.all(reset_envs_idx):
                break
        
        self.was_collision_updated = False

        self.collision_env_idx = collision_envs_idx
        self.dones_env_idx = dones_envs_idx

        if self.mode == 'eval':
            self.path_tracker.record(
                rover_positions= self.rover_mngr.get_rovers_pos(to_tensor=True)
            )
            # self.trajectory_recorder.record_step(current_rover_positions=self.rover_mngr.get_rovers_pos(to_tensor=True, mode='2d'), goal_pos=self.target_pos[...,:2])
            # self.trajectory_recorder.record_step(current_rover_positions=self.rover_mngr.get_rovers_pos(to_tensor=True, mode='2d'))

        self._reset_idx(reset_envs_idx.nonzero(as_tuple=False).reshape(-1))

        return envs_states.reshape(self.num_envs*self.num_rl_agents, self.num_states), reset_envs_idx
    
    def get_collision_idx(self):
        return self.collision_env_idx
    
    def get_done_idx(self):
        return self.dones_env_idx
    
    
    def _get_all_rovers_vel(self,actions):
        '''
        This function combines the actions of the rl rovers and the non rl rovers
        '''
        vels = torch.zeros((self.num_envs, self.num_agents, self.num_actions), device=self.device)
        vels[:,self.rl_agent_id,:] = actions
        return vels
    
    def _step_computation(self):
        # This function is to avoid repeated computations in reward functions, get states function, check collisions, and other functions.
        self._temp_target_distance = self._get_rover_2_feature_distance(self.target_pos, mode='2d')
        if self.obstacles_enabled:
            # self._temp_obstacle_distance_only_feature_radii = self._get_rover_2_feature_distance(self.obstacle_pos, mode='2d',use_radii=True, radii=self.obstacle_radii,use_only_feature_radii=True)
            self._temp_obstacles_distance = self.obs_mngr.get_distances(mode='2d',use_radii=True) #self._get_rover_2_feature_distance(self.obstacle_pos, mode='2d',use_radii=True, radii=self.obstacle_radii, use_only_feature_radii=False)
          
    def start_recording(self):
        if self.entities_cfg.camera.record:
            for i in range(len(self.entities_cfg.camera.pos)):
                self.camera[i].start_recording()
    
    def stop_recording(self):
        if self.entities_cfg.camera.record:
            for i in range(len(self.entities_cfg.camera.pos)):
                video_filename = f"{self.log_path}/{self.entities_cfg.camera.filename+str(i)}.mp4"
                self.camera[i].stop_recording(save_to_filename=video_filename, fps=60)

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
                                  position=(-0.7,0),
                                  display=self.entities_cfg.cloth.visualize)
        
        self.rover_mngr = RoverManager(self.scene, 
                                       self.cloth.info, 
                                       self.logger, 
                                       num_rovers=self.num_agents, 
                                       num_envs=self.num_envs, 
                                       rover_params=self.entities_cfg.rovers, 
                                       comm_radius=self.rl_cfg.communication_radius,
                                       rl_ids=self.rl_agent_id,
                                       obs_radius=None)
        
                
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
        
        return self.env_info
    

    def _resample_obstacles(self, envs_ids, init=False):
        
        if self.obstacles_enabled:

            #boxes 
            # box_positions = torch.empty((self.num_envs, self.obs_mngr.cfg.boxes.num, 3), device=gs.device, dtype=gs.tc_float)
            box_z = self.obs_mngr.box_mngr.cfg.height/2

            box_xy = torch.tensor([
                    [10,  4.0 ],
                    [10, -4.0 ],
                    ], device=gs.device, dtype=gs.tc_float)  # [N, 2]
            
            box_z_col = torch.full((len(box_xy), 1), box_z, device=gs.device, dtype=gs.tc_float)
            box_env0_positions = torch.cat([box_xy, box_z_col], dim=-1)  # [N, 3]

            box_positions = box_env0_positions.unsqueeze(0).expand(self.num_envs, -1, -1).clone()


            #cylinders
            # cylinder_positions = torch.empty((self.num_envs, self.obs_mngr.cfg.cylinders.num, 3), device=gs.device, dtype=gs.tc_float)

            cyl_z = self.obs_mngr.cfg.cylinders.height / 2

            cyl_xy = torch.tensor([
                    [2.0,  0.0 ],
                    [3.0,   -2 ],
                    [4,      2 ],
                    [5,      0 ],
                    [7,     -2 ],
                    [8,      1 ],
                    [10,     2 ],
                    [10,    -1 ],
                    [12,     1 ],
                    [14,   0.2 ],
                    [15,    -2 ],
                    [16,     2 ],
                    # [16,     0 ],
                    [17,    -1.6 ], #1.5
                    # [17,    -1 ],
                    [17,     0.75 ]
                    ], device=gs.device, dtype=gs.tc_float)  # [N, 2]

            cyl_z_col = torch.full((len(cyl_xy), 1), cyl_z, device=gs.device, dtype=gs.tc_float)
            cyl_env0_positions = torch.cat([cyl_xy, cyl_z_col], dim=-1)  # [N, 3]

            cylinder_positions = cyl_env0_positions.unsqueeze(0).expand(self.num_envs, -1, -1).clone()

            self.obs_mngr.set_positions(box_positions, cylinder_positions)

            self.obstacle_pos = self.obs_mngr.get_positions()


    def _resample_target(self, envs_idx):
        """
        Vectorized goal resampling. Enforces goal placement outside agent boundaries 
        while ignoring obstacle constraints for initial environment setup.
        
        Args:
            envs_idx (Tensor): Indices of environments requiring target resampling.
        """
      
        self.target_pos[envs_idx] = torch.tensor((20,0,1), device=gs.device, dtype=gs.tc_float)


    # def _resample_target(self, envs_idx):
    #     """
    #     Randomly place the goal inside the corridor delimited by the two boxes,
    #     at least 20 cm away from every obstacle (cylinders and box surfaces).
    #     """
    #     MIN_DIST = 0.20          # metres
    #     MAX_TRIES = 200

    #     n = len(envs_idx)

    #     # ── Corridor bounds (derived from box geometry) ──────────────────────
    #     box_half_len   = self.obs_mngr.box_mngr.cfg.length / 2   # 11.0
    #     box_half_width = self.obs_mngr.box_mngr.cfg.width  / 2   # 1.0
    #     box_cx = 10.0                                             # common x-centre

    #     # Inner edges of the two boxes define the y corridor
    #     # Box at y=+4 → inner edge at y = 4 - 1 = +3
    #     # Box at y=-4 → inner edge at y = -4 + 1 = -3
    #     x_min = box_cx - box_half_len + 0.5   #  -0.5  (small margin from ends)
    #     x_max = box_cx + box_half_len - 0.5   #  20.5
    #     y_min = -4.0 + box_half_width + MIN_DIST  # -3.8
    #     y_max =  4.0 - box_half_width - MIN_DIST  # +3.8

    #     goal_z = self.target_pos[0, 2]   # keep whatever z is already used

    #     # ── Obstacle data (shared across envs – obstacles don't change) ───────
    #     # Cylinders: [N_cyl, 2]  (x, y)
    #     cyl_xy  = self.obs_mngr.cyl_mngr.positions[0, :, :2]   # [N_cyl, 2]
    #     cyl_r   = self.obs_mngr.cyl_mngr.cfg.radius             # scalar

    #     # Boxes: use box SDF (already vectorised in the manager)
    #     box_xy  = self.obs_mngr.box_mngr.positions[0, :, :2]    # [N_box, 2]
    #     box_he  = self.obs_mngr.box_mngr._half_extents_base      # [2]  (lx, ly)

    #     # ── Sample until every environment has a valid goal ───────────────────
    #     accepted = torch.zeros(n, dtype=torch.bool, device=gs.device)
    #     result   = torch.zeros(n, 3, dtype=gs.tc_float, device=gs.device)

    #     for _ in range(MAX_TRIES):
    #         if accepted.all():
    #             break

    #         pending = (~accepted).sum().item()

    #         # Random candidates in the corridor  [pending, 2]
    #         cands = torch.zeros(pending, 2, device=gs.device, dtype=gs.tc_float)
    #         cands[:, 0] = (torch.rand(pending, device=gs.device) * (x_max - x_min) + x_min)
    #         cands[:, 1] = (torch.rand(pending, device=gs.device) * (y_max - y_min) + y_min)

    #         # ── Distance to cylinders ─────────────────────────────────────────
    #         # [pending, N_cyl]
    #         diff_cyl  = cands.unsqueeze(1) - cyl_xy.unsqueeze(0)
    #         dist_cyl  = torch.linalg.norm(diff_cyl, dim=-1) - cyl_r   # signed clearance
    #         ok_cyl    = dist_cyl.min(dim=1).values >= MIN_DIST          # [pending]

    #         # ── Distance to box surfaces (box SDF) ───────────────────────────
    #         # [pending, N_box]
    #         diff_box  = cands.unsqueeze(1) - box_xy.unsqueeze(0)        # [pending, N_box, 2]
    #         clamped   = torch.clamp(diff_box, -box_he, box_he)
    #         residual  = diff_box - clamped                               # zero inside box
    #         dist_box  = torch.linalg.norm(residual, dim=-1)             # [pending, N_box]
    #         ok_box    = dist_box.min(dim=1).values >= MIN_DIST           # [pending]

    #         ok = ok_cyl & ok_box   # [pending]

    #         # Write accepted candidates back into the result buffer
    #         pending_indices = (~accepted).nonzero(as_tuple=True)[0]
    #         newly_accepted  = pending_indices[ok]
    #         result[newly_accepted, :2] = cands[ok]
    #         result[newly_accepted,  2] = goal_z
    #         accepted[newly_accepted]   = True

    #     # Fallback: any still-pending env gets the corridor centre
    #     if not accepted.all():
    #         fallback = ~accepted
    #         result[fallback, 0] = (x_min + x_max) / 2
    #         result[fallback, 1] = 0.0
    #         result[fallback, 2] = goal_z

    #     self.target_pos[envs_idx] = result



    def _update_target_position(self):
        if self.env_cfg.show_viewer:
            # if self.mode == 'eval':
            #     self.target_pos = self.target_pos + self.target_pos*self.dt*0.03 #move target in eval to show that the rovers are following it, this is not used for training    
            self.target.set_pos(self.target_pos, zero_velocity=True)


    def _add_obstacle_entities(self):

        if self.obstacles_enabled:

            self.obstacles = []
            fixed_obstacle = False
            if self.mode == 'eval':
                fixed_obstacle = True
            box_positions = self.obs_mngr.box_mngr.get_positions()
            for box in range(self.obs_mngr.cfg.boxes.num):
                self.obstacles.append(self.scene.add_entity(
                        morph=gs.morphs.Box(pos=box_positions[0,box].cpu().numpy(),
                                            size=(self.obs_mngr.cfg.boxes.length,self.obs_mngr.cfg.boxes.width, self.obs_mngr.cfg.boxes.height),
                                            visualization= self.env_cfg.show_viewer,
                                            fixed=fixed_obstacle),
                ))  
            cylinder_positions = self.obs_mngr.cyl_mngr.get_positions()
            for cyl in range(self.obs_mngr.cfg.cylinders.num):
                self.obstacles.append(self.scene.add_entity(
                        morph=gs.morphs.Cylinder(pos=cylinder_positions[0,cyl].cpu().numpy(),
                                                    visualization=self.env_cfg.show_viewer,
                                                    height=self.obs_mngr.cfg.cylinders.height,
                                                    radius=self.obs_mngr.cfg.cylinders.radius,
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
            obstacles_angles = self.obs_mngr.get_angles()[:,self.rl_agent_id,:]/torch.pi# self._get_angle_to_feature(self.obstacle_pos)[:,self.rl_agent_id,:]/torch.pi

            _, obstacles_min_distances_idx = torch.min(obstacles_distances, dim=-1, keepdim=True)

            temp_obstacle_distance = torch.gather(input=obstacles_distances, dim=-1, index=obstacles_min_distances_idx)
            temp_obstacle_angle = torch.gather(input=obstacles_angles, dim=-1, index=obstacles_min_distances_idx)
            temp_init_obstacle_distance = torch.gather(input=self.init_obstacles_distance_buf[:,self.rl_agent_id,:], dim=-1, index=obstacles_min_distances_idx)

            obstacles_idx = (temp_obstacle_distance  <= self.reward_cfg.distances.obs)

            # obstacle_distance[obstacles_idx] = torch.clamp(temp_obstacle_distance[obstacles_idx] / temp_init_obstacle_distance[obstacles_idx] , 0.0, 1.0)
            obstacle_distance[obstacles_idx] = torch.clamp(temp_obstacle_distance[obstacles_idx] /self.reward_cfg.distances.obs , 0.0, 1.0)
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
   
        
   

    def _at_target(self):

        target_distance = self._temp_target_distance.clone() #self._get_rover_2_feature_distance(self.target_pos, mode='2d')

        target_distance_idx = (self.reward_cfg.distances.goal < target_distance)
        target_reached_idx = (target_distance < self.reward_cfg.distances.goal)

        if self.num_rl_agents == 1 and self.num_agents == 1:         
            target_reached_envs_idx = torch.any(torch.any(target_reached_idx,dim=-1),dim=-1)

        else:
            target_distance_non_rl_agents = target_distance[:,self.non_rl_agent_id,:]
            target_distance_rl_agents = target_distance[:,self.rl_agent_id,:] - self.init_distance_to_leader_buf[:,self.rl_agent_id,:] # we add the initial distance to the leader for the rl agents because we want to give them the reward of reaching the target when they reach the formation center, this is because in the formation control task, the target is the formation center

            target_reached_non_rl_idx = (target_distance_non_rl_agents < self.reward_cfg.distances.goal) 
            target_reached_non_rl_envs_idx = torch.any(torch.any(target_reached_non_rl_idx,dim=-1),dim=-1)

            target_reached_rl_idx = (target_distance_rl_agents < self.reward_cfg.distances.goal) 
            target_reached_rl_envs_idx = torch.any(torch.any(target_reached_rl_idx,dim=-1),dim=-1) # TODO: change this for rl agents > 1, it should be torch.all

            target_reached_envs_idx = (target_reached_non_rl_envs_idx & target_reached_rl_envs_idx)


        return target_distance, target_distance_idx, target_reached_idx, target_reached_envs_idx

  
    
