import genesis as gs
import math
import torch
import numpy as np
from env.tracerManager import TracerManager
from env.clothManager import ClothManager
from env.tracer.tracer import Tracer



class ClothTransportEnv:
    GOAL_RADIUS=0.1 #in cm
    def __init__(self, env_cfg, logger, show_viewer=False, eval_mode=False):

        self.env_cfg = env_cfg['sim']
        self.rl_cfg = env_cfg['rl']
        self.entities_cfg = env_cfg['entities']
        self.logger = logger
        self.info = {}
                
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

        
        self._add_camera()
        self._add_scene_entities()

        if eval_mode:
            self._eval_env()
        else:
            self._training_env()

        self._generate_obstacles()
        self._generate_goal()
        
        self._add_obstacle_entities()

        
        self.scene.build(n_envs=self.num_envs)
                 

        # # build scene
        # self.scene.build(n_envs=self.num_envs,env_spacing=(5,5)) #compile_kernels=True
        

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
        self.reset()
        self._pre_run_setup()

        #TODO: reset function to randomize position of cloth, tracers and obstacles
     
    def _pre_run_setup(self):
        #Function to wait for the objects to follow the physics and settle down before the simulation starts
        if self.env_cfg["visualize_target"]:  
            self.cloth.get_cloth_closest_particle_to_robot_sphere(self.tracer_mngr)
            self.cloth.fix_cloth_particles(tracer_mngr=self.tracer_mngr)

        load_env_time = 1/(self.dt)
        for i in range(int(load_env_time)):
            if self.env_cfg["visualize_target"]:  
                self.target.set_pos(self.commands, zero_velocity=True)
                self.cloth.update_motion(tracer_mng=self.tracer_mngr)                
            self.scene.step()

    
    def reset(self):
        pass



    def step(self):
        
        self._move_tracer(move=True)
        
         
        if self.env_cfg["visualize_target"]:
            self.cloth.update_motion(tracer_mng=self.tracer_mngr)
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
                    scale=self.GOAL_RADIUS, #is also the scale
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

        self.cloth = ClothManager(self.scene,self.entities_cfg, position=(0,0), display=self.env_cfg["visualize_target"]) 
        self.tracer_mngr = TracerManager(self.scene, self.cloth.info, self.logger, num_tracers=self.rl_cfg['n_agents'])

        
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
            
    def get_env_info(self):
        self.env_info = {}
        self.env_info["info"] = self.info
        self.env_info["entities"] = {}
        self.env_info["entities"]["cloth"] = self.cloth.info
        self.env_info["entities"]["tracer_manager"] = {}
        self.env_info["entities"]["tracer_manager"]["info"] = self.tracer_mngr.info
        for i in range(self.tracer_mngr.info["num_tracers"]):
            tracer_str = "tracer_"+str(i)
            self.env_info["entities"]["tracer_manager"][tracer_str] = self.tracer_mngr.tracers[i].info
        return self.env_info
        

    def _eval_env(self):
        self.env_bounds = [-50, 50, -50, 50]

    def _training_env(self): 
        MIN_OBSTACLES = 1
        MAX_OBSTACLES = 5
        X_BOUNDARY = 50
        Y_BOUNDARY = 50
        OBSTACLES_RADIUS_RANGE = [0.2, 5] #from 20 cm to 5 meters 
        
        self.env_bounds = [-X_BOUNDARY, X_BOUNDARY, -Y_BOUNDARY, Y_BOUNDARY]
        self.num_obstacles = int(torch.randint(low=MIN_OBSTACLES, high=MAX_OBSTACLES + 1, size=(1,), device=gs.device, dtype=gs.tc_float))
        self.env_obstacle_radius_range = OBSTACLES_RADIUS_RANGE
        self.info['env_bounds'] = self.env_bounds
        self.info['num_obstacles'] = self.num_obstacles
        self.info['obstacles_radius_range'] = self.env_obstacle_radius_range

        # #Wall to delimit simulation
        # self.env_wall_box_size = (200,2,5) 
        # self.scene.add_entity(
        #     morph=gs.morphs.Box(pos=(0,100,5),
        #                         size=self.env_wall_box_size,
        #                         visualization=self.env_cfg["visualize_target"]),
        # )
        # self.scene.add_entity(
        #     morph=gs.morphs.Box(pos=(0,-100,5),
        #                         size=self.env_wall_box_size,
        #                         visualization=self.env_cfg["visualize_target"]),
        # )
        # self.scene.add_entity(
        #     morph=gs.morphs.Box(pos=(101,0,5),
        #                         size=self.env_wall_box_size,
        #                         euler=(0,0,90),
        #                         visualization=self.env_cfg["visualize_target"]),
        # )
        # self.scene.add_entity(
        #     morph=gs.morphs.Box(pos=(-101,0,5),
        #                         size=self.env_wall_box_size,
        #                         euler=(0,0,90),
        #                         visualization=self.env_cfg["visualize_target"]),
        # )

        
        

    def _move_tracer(self,move=True): #TODO: pass this function to tracerManager
        if move:
            linear_vel = -50.0
            angular_vel = 0 #[50.0,50, -50,-50]
            # # tracer_wheels_vel=np.array([vel, vel, vel, vel])
            # tracer_wheels_vel=np.array([vel, vel, vel, vel])
            # tracer_wheels_vel= np.vstack((tracer_wheels_vel,-tracer_wheels_vel))
            env_id = np.array([0])   # the velociyt that corresponds to each environment 
            velocity =self.tracer_mngr.tracers[0].calc_wheel_velocities(linear_vel,angular_vel)
            # vel =np.vstack([velocity,-velocity])
            vel =velocity
        
            for agent_idx in range(self.tracer_mngr.info["num_tracers"]):
                self.tracer_mngr.tracers[agent_idx].agent.control_dofs_velocity(
                        # Minus sign is a hack to achieve forward motion
                        # Probably wheel joint should be rotated to fix this
                        vel, #TODO: vectorize this so it outputs all the velocities of the agents for all envs
                        dofs_idx_local=self.tracer_mngr.tracers[agent_idx].dofs_idx,
                        envs_idx=env_id
                )

            


    def _generate_obstacles(self):
        """
        Generates obstacle positions, avoiding collision with batched robot formations,
        where each obstacle has a unique, randomly generated radius.
        
        Args:
            num_envs (int): The number of parallel environments (batch size).
            num_obstacles (int): The number of obstacles to place in *each* environment.
            robot_positions (torch.Tensor): Positions of all robots. Shape [num_envs, num_robots, 3].
            robot_radius (float): Effective collision radius of the robots.
            obstacle_radius (float): Effective collision radius of the obstacles.
            env_bounds (tuple): (min_x, max_x, min_y, max_y) defining the generation area.
            device (torch.device): Tensor device (e.g., 'cuda', 'cpu').
            dtype (torch.dtype): Tensor data type (e.g., torch.float32).
            obstacle_radius_range (tuple): (min_radius, max_radius) for obstacle generation.
            ...

        Returns:
            torch.Tensor: Safe obstacle positions. Shape [num_envs, num_obstacles, 3].
        """
        
        # --- 1. Setup Parameters and Radii Generation ---
        min_x, max_x, min_y, max_y = self.env_bounds
        min_obs_r, max_obs_r = self.env_obstacle_radius_range

        robot_positions = torch.tensor(np.repeat(self.tracer_mngr.info["positions"][np.newaxis, :, :], self.num_envs, axis=0),device=gs.device,dtype=gs.tc_float)
                
        # 🌟 NEW: Generate a unique radius for EVERY potential obstacle slot
        # Shape: [num_envs, num_obstacles]
        rand_range = max_obs_r - min_obs_r
        obstacle_radii = torch.rand(self.num_envs, self.num_obstacles, device=gs.device, dtype=gs.tc_float) * rand_range + min_obs_r
        
        # Array to store the final, safe obstacle positions
        obs_pos = torch.zeros((self.num_envs, self.num_obstacles, 3), device=gs.device, dtype=gs.tc_float)
        
        # Tensor to track how many obstacles have been placed in each environment
        placed_count = torch.zeros(self.num_envs, dtype=torch.long, device=gs.device)
        
        # --- 2. Iterative Placement ---
        max_attempts = self.num_obstacles * 100 
        attempt_count = 0
        
        while torch.any(placed_count < self.num_obstacles) and attempt_count < max_attempts:
            attempt_count += 1
            
            # A. Identify environments that still need obstacles
            envs_to_fill = (placed_count < self.num_obstacles).nonzero(as_tuple=True)[0]
            num_candidates = len(envs_to_fill)
            
            if num_candidates == 0:
                break
                
            # Generate random X and Y positions
            rand_x = torch.rand(num_candidates, 1, device=gs.device, dtype=gs.tc_float) * (max_x - min_x) + min_x
            rand_y = torch.rand(num_candidates, 1, device=gs.device, dtype=gs.tc_float) * (max_y - min_y) + min_y
            candidate_pos = torch.cat([rand_x, rand_y, torch.ones_like(rand_x)*5], dim=1).unsqueeze(1) # Shape [num_candidates, 1, 3]

            # 🌟 NEW: Get the radius for the *next* obstacle slot in each environment
            # The index for the required radius is placed_count[envs_to_fill]
            candidate_radii_indices = placed_count[envs_to_fill]
            
            # We need the radii corresponding to the specific (env, obstacle) slot we're trying to fill
            # This is a gather operation: obstacle_radii[env_idx, obs_idx]
            candidate_radii = obstacle_radii[envs_to_fill, candidate_radii_indices] # Shape [num_candidates]
            
            # B. Check Collisions (Vectorized)

            # 🌟 NEW: Calculate the minimum required squared distance for each candidate
            # Required separation is (robot_radius + candidate_radius)**2
            # We need to reshape candidate_radii to [num_candidates, 1] to broadcast against robots [num_candidates, num_robots]
            
            # [num_candidates, 1] + [num_candidates, num_robots] (robot_radius broadcasts)
            required_separation = (Tracer.radius + candidate_radii.unsqueeze(1))**2
            
            # Select the relevant robot positions 
            current_robot_pos = robot_positions[envs_to_fill] # Shape: [num_candidates, num_robots, 3]
            
            # Calculate squared distance between candidate and all robots
            distance_sq = torch.sum((current_robot_pos - candidate_pos)**2, dim=-1) # Shape [num_candidates, num_robots]
            
            # Collision check: Check if distance_sq < required_separation (element-wise check)
            collides = torch.any(distance_sq < required_separation, dim=1) # Shape [num_candidates]
            
            # C. Place Safe Candidates
            
            safe_candidates = candidate_pos[~collides]
            safe_envs_indices = envs_to_fill[~collides]
            num_safe = safe_candidates.shape[0]
            
            if num_safe > 0:
                # Place one obstacle at a time
                for i in range(num_safe):
                    env_idx = safe_envs_indices[i].item()
                    start_obs_idx = placed_count[env_idx].item()
                    
                    # Place the position into the final tensor
                    obs_pos[env_idx, start_obs_idx, :] = safe_candidates[i, 0, :]
                    placed_count[env_idx] += 1
                        
        if torch.any(placed_count < self.num_obstacles):
            self.logger.warning(f"\U000026A0: Could only place {placed_count.min().item()} out of {self.num_obstacles} obstacles in some environments after {max_attempts} attempts.")
        
        self.obs_pos = obs_pos
        self.obstacle_radii = obstacle_radii
        # self.info["obs_pos"] = self.obs_pos
        # self.info["obstacle_radii"] = self.obstacle_radii


    def _generate_goal(self):
        """
        Generates a single goal position for each environment, avoiding collision 
        with robots and existing obstacles.

        Args:
            ... (Inputs similar to obstacle generation)
            obstacle_radii (torch.Tensor): Radii of ALL existing obstacles. Shape [num_envs, num_obstacles].

        Returns:
            torch.Tensor: Safe goal positions. Shape [num_envs, 1, 3].
        """
        
        min_x, max_x, min_y, max_y = self.env_bounds
        
        # Required distance squared for robot-goal and obstacle-goal checks
        min_dist_sq_robot = (Tracer.radius + self.GOAL_RADIUS)**2
        
        num_obstacles = self.obs_pos.shape[1]
        
        # Array to store the final, safe goal position for each environment
        goal_pos = torch.zeros((self.num_envs, 1, 3), device=gs.device, dtype=gs.tc_float)
        
        # Tensor to track which environments still need a goal
        needs_goal = torch.ones(self.num_envs, dtype=torch.bool, device=gs.device)

        robot_positions = torch.tensor(np.repeat(self.tracer_mngr.info["positions"][np.newaxis, :, :], self.num_envs, axis=0),device=gs.device,dtype=gs.tc_float)
        
        max_attempts = 1000 # Higher safety limit since we're generating only one point
        attempt_count = 0
        
        while torch.any(needs_goal) and attempt_count < max_attempts:
            attempt_count += 1
            
            # A. Identify environments and generate candidates
            envs_to_fill = needs_goal.nonzero(as_tuple=True)[0]
            num_candidates = len(envs_to_fill)
            
            if num_candidates == 0:
                break
                
            # Generate random X and Y coordinates (Shape: [num_candidates, 1])
            rand_x = torch.rand(num_candidates, 1, device=gs.device, dtype=gs.tc_float) * (max_x - min_x) + min_x
            rand_y = torch.rand(num_candidates, 1, device=gs.device, dtype=gs.tc_float) * (max_y - min_y) + min_y
            
            # Candidate position (Shape: [num_candidates, 1, 3])
            candidate_pos = torch.cat([rand_x, rand_y, torch.zeros_like(rand_x)], dim=1).unsqueeze(1)
            
            # B. Collision Check (Robots)
            
            current_robot_pos = robot_positions[envs_to_fill] # Shape: [num_candidates, num_robots, 3]
            
            # Squared distance between candidate and all robots
            distance_sq_robot = torch.sum((current_robot_pos - candidate_pos)**2, dim=-1) # [num_candidates, num_robots]
            
            # Collision check: True if it collides with ANY robot
            collides_robot = torch.any(distance_sq_robot < min_dist_sq_robot, dim=1) # [num_candidates]
            
            # C. Collision Check (Obstacles)
            
            current_obs_pos = self.obs_pos[envs_to_fill] # Shape: [num_candidates, num_obstacles, 3]
            current_obs_radii = self.obstacle_radii[envs_to_fill] # Shape: [num_candidates, num_obstacles]
            
            # Required separation: (obstacle_radius + goal_radius)^2
            # current_obs_radii.unsqueeze(1) -> [num_candidates, 1, num_obstacles]
            # min_dist_sq_obs: [num_candidates, num_obstacles]
            min_dist_sq_obs = (current_obs_radii + self.GOAL_RADIUS)**2
            
            # Squared distance between candidate and all obstacles
            distance_sq_obs = torch.sum((current_obs_pos - candidate_pos)**2, dim=-1) # [num_candidates, num_obstacles]

            # Collision check: True if it collides with ANY obstacle
            collides_obstacle = torch.any(distance_sq_obs < min_dist_sq_obs, dim=1) # [num_candidates]
            
            # D. Combined Check and Placement
            
            # True if it collides with EITHER robots OR obstacles
            collides_final = collides_robot | collides_obstacle 
            
            # Get the indices of the candidates that ARE SAFE
            safe_candidates_indices = (~collides_final).nonzero(as_tuple=True)[0]
            
            if safe_candidates_indices.numel() > 0:
                # Indices in the batch (envs_to_fill) that succeeded
                succeeded_envs_indices = envs_to_fill[safe_candidates_indices]
                
                # Place the safe goal positions
                goal_pos[succeeded_envs_indices] = candidate_pos[safe_candidates_indices]
                
                # Mark these environments as done
                needs_goal[succeeded_envs_indices] = False
                
        # Check for failure to place a goal
        if torch.any(needs_goal):
            unplaced_envs = needs_goal.nonzero(as_tuple=True)[0].tolist()
            self.logger.warning(f"\U000026A0: Failed to place goals in environments: {unplaced_envs} after {max_attempts} attempts. Check environment crowding.")
            
        self.commands = goal_pos.squeeze(1)



    def _add_obstacle_entities(self):
        self.obstacles = []
        for i in range(self.num_obstacles):
            self.obstacles.append(self.scene.add_entity(
                    morph=gs.morphs.Cylinder(pos=self.obs_pos[0,i].cpu().numpy(),
                                    visualization=self.env_cfg["visualize_target"],
                                    height=5,
                                    radius=self.obstacle_radii[0,i].cpu().numpy()),
            ))
