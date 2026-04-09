import torch
import genesis as gs
import math
import numpy as np
from types import SimpleNamespace as SN
from genesis.utils.geom import (
    transform_by_quat,
    inv_quat
)


from lib.constants import WARNING_STR
from env.ClothTransportContinuousActionsTest.kobuki.kobuki import KobukiBase
from env.ClothTransportContinuousActionsTest.kobuki.kobuki import Kobuki
from env.ClothTransportContinuousActionsTest.kobuki.kobuki import KobukiController

ROVER_BASE_CLASSES = [KobukiBase]
ROVER_CLASSES = [Kobuki]
ROVER_CTRL_CLASSES = [KobukiController]

ROVER = ROVER_CLASSES[0]
ROVER_BASE = ROVER_BASE_CLASSES[0]
ROVER_CTRL = ROVER_CTRL_CLASSES[0]



class RoverManager():
    min_separation = 0.2 #minimum space between tracers
    COMM_PROBABILITY = 0.5
    COMM_RADIUS = 1.0 # Communication radius

    def __init__(self,scene, cloth_info, logger, num_rovers, num_envs, rover_params, comm_radius=COMM_RADIUS, rl_ids=None, obs_radius=None):
        self.rovers = []
        self.num_rovers = num_rovers
        self.num_envs = num_envs
        self.envs_idx = torch.arange(self.num_envs, device=gs.device, dtype=gs.tc_int)

        self.info = SN()
        self.info.cloth_info = cloth_info 

        self.params = rover_params
        if rl_ids is not None:
           self.params.rl_ids = rl_ids
        
        if obs_radius is not None:
           self.params.obs_radius = obs_radius

        
        self._generate_rovers(scene, logger)
        self.COMM_RADIUS = comm_radius
        self.ROVERS_RADII = torch.full((self.num_envs,self.num_rovers,1),ROVER_BASE.RADIUS,device=gs.device,dtype=gs.tc_float).contiguous()
        
    
    def _generate_rovers(self, scene, logger):
        positions = self._get_rovers_init_position(logger)
        self.num_rovers = len(positions)
        self.positions = torch.tensor(np.repeat(positions[np.newaxis, :, :], self.num_envs, axis=0), device=gs.device, dtype=gs.tc_float) # stores the init position 
        for i in range(self.num_rovers):
            type = 'standard'
            if i in self.params.rl_ids:
                if i == 0:
                    type = 'leader'
                else:
                    type = 'rl'
            
            self.rovers.append(ROVER(scene, positions[i], type))

        # self.positions = torch.tensor([[[ 0.0500,  0.0000,  0.0000],
        #                                 [-1.4500,  0.5625,  0.0000],
        #                                 [-1.4500, -0.5625,  0.0000],
        #                                 [-0.7000, -0.2625,  0.0000],
        #                                 [-1.6000,  0.0000,  0.0000],
        #                                 [-0.7000,  0.2625,  0.0000]]], device='cuda:0')
     
    def _get_rovers_init_position(self,logger):
        if self.num_rovers == 1:
            rovers_pos = [[0.0, 0.0]]
            z_starting_value = ROVER_BASE.Z_INITIAL_VALUE #RoverBase z starting value
            return np.hstack([np.array(rovers_pos), np.array(z_starting_value).repeat(len(rovers_pos),axis=0)[:,None]])#concatenate z value

        rovers_pos = []
        cloth_pos = self.info.cloth_info.position[0:2]
        cloth_dim_half = self.info.cloth_info.scaled_dim.cpu().numpy()/2 
        robot_dim = ROVER_BASE.DIM[0:2] #x,y dimensions

        hx = cloth_dim_half[0]
        hy = cloth_dim_half[1]

        corner_offsets = np.array([
            [ hx,  hy], # Top-Right
            [-hx,  hy], # Top-Left
            [-hx, -hy], # Bottom-Left
            [ hx, -hy]  # Bottom-Right
        ])

        # Calculate the absolute corner positions
        corner_positions = cloth_pos + corner_offsets

        if self.num_rovers >= 4:
            rovers_pos.extend(corner_positions.tolist())
        else:
            # If fewer than 4, placing on the available corners
            rovers_pos.extend(corner_positions[:self.num_rovers].tolist())
            # Stop here if not enough robots for corners
            # (The rest of the logic assumes num_tracers >= 4 for simplicity)
            # You would return the positions here if num_tracers < 4

        # --- 2. Define Edges and Available Space (UPDATED) ---

        # The dimension of the robot that runs parallel to the edge:
        # Edges: [Right (Y-axis), Top (X-axis), Left (Y-axis), Bottom (X-axis)]
        robot_dim_on_edge = [robot_dim[1], robot_dim[0], robot_dim[1], robot_dim[0]]

        # Total length of the edges (between centers of corner robots)
        edge_lengths = [2 * hy, 2 * hx, 2 * hy, 2 * hx] # Note the order: Y, X, Y, X

        # Space occupied by the two corner robots along the edge (e.g., 2 * robot_dim_y / 2)
        # The total available distance is: Edge Length - (1 * dim_on_edge)
        available_lengths = [L - dim for L, dim in zip(edge_lengths, robot_dim_on_edge)]

        # Calculate max robots that can be added to each edge
        max_addable_per_edge = []
        for L_avail, dim_on_edge in zip(available_lengths, robot_dim_on_edge):
            # A single "slot" needed for an added robot is its dimension plus the minimum separation.
            slot_size = dim_on_edge + self.min_separation
            
            # Calculate how many full slots fit in the available length L_avail
            if L_avail > 0:
                max_addable = math.floor(L_avail / slot_size)
            else:
                max_addable = 0
            max_addable_per_edge.append(max_addable)

        # Total robots remaining to place
        robots_remaining = self.num_rovers - len(rovers_pos)

        # --- 3. Place Remaining Robots Evenly (UPDATED STEP SIZE) ---
        if robots_remaining > 0:
            
            # Define Edge Vectors and Starting Positions (Corner to Corner)
            # The edges now match the dimensions used above:
            # Edge 0: Right (B-R to T-R) - along Y-axis, uses robot_dim[1]
            # Edge 1: Top (T-R to T-L) - along X-axis, uses robot_dim[0]
            # Edge 2: Left (T-L to B-L) - along Y-axis, uses robot_dim[1]
            # Edge 3: Bottom (B-L to B-R) - along X-axis, uses robot_dim[0]
            edges = [
                (corner_positions[3], corner_positions[0]), # 0: Right (Y)
                (corner_positions[0], corner_positions[1]), # 1: Top (X)
                (corner_positions[1], corner_positions[2]), # 2: Left (Y)
                (corner_positions[2], corner_positions[3])  # 3: Bottom (X)
            ]
            
            # Calculate the number of new robots to place on each edge (Same alternating logic)
            num_to_add = [0, 0, 0, 0]
            current_edge_index = 0
            exit_loop_counter = 0
            while robots_remaining > 0:
                if num_to_add[current_edge_index] < max_addable_per_edge[current_edge_index]:
                    num_to_add[current_edge_index] += 1
                    robots_remaining -= 1
                    exit_loop_counter = 0
                if exit_loop_counter >3:
                    logger.warning(f"{WARNING_STR} NUMBER OF ROBOTS EXCEED THE ALLOWED ONE, CONTINUING WITH {self.num_rovers-robots_remaining} FROM {self.num_rovers} REQUESTED {WARNING_STR}")
                    break
                exit_loop_counter += 1
                current_edge_index = (current_edge_index + 1) % 4

            # Now, place the calculated number of robots on each edge
            for i in range(4): # Loop through the 4 edges
                
                start_corner, end_corner = edges[i]
                N = num_to_add[i]
                
                if N > 0:
                    edge_vector = end_corner - start_corner
                    
                    # The total number of segments is N (new robots) + 1 (spacing at ends/between)
                    total_slots = N + 1
                    
                    # The distance between the centers of the added robots (to keep spacing equal)
                    # The edge length is already calculated edge_lengths[i]
                    step_size = edge_lengths[i] / total_slots
                    
                    # Normalise the edge vector to get direction
                    direction_unit_vector = edge_vector / np.linalg.norm(edge_vector)
                    
                    for j in range(1, total_slots): # j = 1, 2, ..., N
                        # Start Corner + (j * step_size) * direction_unit_vector
                        new_pos = start_corner + j * step_size * direction_unit_vector
                        rovers_pos.append(new_pos.tolist())
        # --- 4. Final Output ---
        # Convert the list of positions back to a NumPy array for use
        z_starting_value = ROVER_BASE.Z_INITIAL_VALUE #RoverBase z starting value
        return np.hstack([np.array(rovers_pos), np.array(z_starting_value).repeat(len(rovers_pos),axis=0)[:,None]]) #concatenate z value
    
    def get_rovers_num(self):
        return self.num_rovers
    
    def update_non_rl_num_agents(self, num_non_rl_rovers):
        self.num_rl_rovers = self.num_rovers - num_non_rl_rovers
        self.num_non_rl_rovers = num_non_rl_rovers
    
    def init_rovers_ctrl(self):
         # offsets = init_pos - leader_pos
        init_pos = self.get_rovers_init_pos()[:,self.params.ids,:]
        offsets = (init_pos - init_pos[:, self.params.leader_id])[..., :2]
        self.rovers_ctrl = ROVER_CTRL(self.num_envs, self.num_non_rl_rovers, offsets, self.params)

    def update_rovers_offset(self):
        init_pos = self.get_rovers_init_pos()[:,self.params.ids,:]
        offsets = (init_pos - init_pos[:, self.params.leader_id])[..., :2]
        self.rovers_ctrl.update_offsets(offsets)

    def update_rl_id(self):
        if torch.randint(0, 2, (1,)).item() == 0:
            non_rl_id = self.params.ids[1]
            rl_id = self.params.rl_ids[0]
            self.params.rl_ids[0] = non_rl_id
            self.params.ids[1] = rl_id
            self.update_rovers_offset()

        
        return self.params.ids, self.params.rl_ids
    
    def step_rovers_ctrl(self, states, goal_pos, obstacles):
        return self.rovers_ctrl.step(states, goal_pos, obstacles)

    def get_rovers_init_pos(self):
        return self.positions.clone()
    
    def reset_rovers(self,env_idx=None, feature_position=None):
        self._reset_rovers_vel(env_idx)
        self._reset_rovers_pos(env_idx, feature_position)
        
    def _reset_rovers_pos(self,env_idx=None, feature_position=None): #TODO: Fix this for multiple agents, only front agents should look at the feature and back agents should look at front agents
        init_position = self.positions.clone()

        if env_idx != None: 
            init_position = init_position[env_idx]
        
        env_idx = self.envs_idx if env_idx == None else env_idx

        init_position = self._get_new_init_pos(env_idx, init_position, feature_position) 
        init_orientation = self._get_yaw_look_at(env_idx, init_position.clone(), feature_position)
        

        for agent_idx in range(self.num_rovers):
            self.rovers[agent_idx].agent.set_pos(init_position[:,agent_idx,:],envs_idx=env_idx, zero_velocity=True)
            self.rovers[agent_idx].agent.set_quat(init_orientation[:,agent_idx,:],envs_idx=env_idx, zero_velocity=True)

    def _get_new_init_pos(self, env_idx, init_position, feature_position=None):
        if feature_position == None: #or self.num_non_rl_rovers == 0:
            return init_position
        
        center = self.get_rovers_formation_center(env_idx)[..., :2] # [N, 2]
        feature_position = feature_position[..., :2]             # [N, 2]
        
        # 2. Calculate the heading angle to the target
        delta = feature_position - center
        yaw = torch.atan2(delta[..., 1], delta[..., 0]) # [N]
        
        # 3. Create Rotation Matrix components
        cos_l = torch.cos(yaw)
        sin_l = torch.sin(yaw)

        R = torch.stack([ torch.stack([cos_l, -sin_l], dim=-1), # (E, 2, 2)
                          torch.stack([sin_l, cos_l], dim=-1)
                        ], dim=1)

        init_position[..., :2] = torch.bmm(init_position[..., :2], R.transpose(1,2))# [N, num_agents, 2]

        return init_position
    
    def _get_yaw_look_at(self, env_idx, rovers_init_position, feature_position=None):
        quats = torch.zeros((env_idx.numel(), self.num_rovers, 4), device=gs.device, dtype=gs.tc_float)

        if feature_position == None:
            quats[:,:,0] = 1
            return quats

        delta = feature_position.unsqueeze(1) - rovers_init_position 
    
        # Derive Yaw Angle (Rotation around Z-axis)
        yaw = torch.atan2(delta[..., 1], delta[..., 0])
        
        # Construct Quaternions [w, x, y, z]
        # Formula for pure yaw rotation: [cos(y/2), 0, 0, sin(y/2)]
        half_yaw = yaw * 0.5
        quats[..., 0] = torch.cos(half_yaw) # Scalar (w)
        quats[..., 3] = torch.sin(half_yaw) # Z-component
        
        return quats

    def _reset_rovers_vel(self,env_idx=None):
        vel = torch.zeros((self.num_envs, self.num_rovers, 2),device=gs.device, dtype=gs.tc_float)
        self.update_vel(vel,env_idx)

    
    def get_rovers_pos(self, to_tensor=False, mode='3d', env_idx=None):
        # tracer_pos= [] 
        # for agent_idx in range(self.info["num_tracers"]):
        #     sphere_link_id = self.tracers[agent_idx].agent.get_link('sphere_sheet_holder_link')
        #     tracer_pos.append(torch.tensor(self.tracers[agent_idx].agent.get_links_pos(links_idx_local=sphere_link_id.idx_local).cpu().squeeze().numpy(),device=gs.device, dtype=gs.tc_float))
        rover_pos= [] 
        for agent_idx in range(self.num_rovers):
            rover_pos.append(self.rovers[agent_idx].agent.get_pos())
        if to_tensor:
            rover_pos = torch.stack(rover_pos, dim=0)
            rover_pos.transpose_(0, 1)
            if mode == '2d':
                rover_pos = rover_pos[..., :2]
            if env_idx != None:
                rover_pos = torch.index_select(input=rover_pos, dim=0, index=env_idx)
        return rover_pos
    
    def get_rovers_sphere_pos(self, to_tensor=False, mode='3d', env_idx=None):
        rover_pos= [] 
        for agent_idx in range(self.num_rovers):
            sphere_link_id = self.rovers[agent_idx].agent.get_link('sphere_sheet_holder_link')
            rover_pos.append(torch.tensor(self.rovers[agent_idx].agent.get_links_pos(links_idx_local=sphere_link_id.idx_local).cpu().squeeze().numpy(),device=gs.device, dtype=gs.tc_float))
        if to_tensor:
            rover_pos = torch.stack(rover_pos, dim=0)
            if self.num_envs == 1:
                rover_pos.unsqueeze_(0)
            else:
                rover_pos.transpose_(0, 1)
            if mode == '2d':
                rover_pos = rover_pos[..., :2]
            if env_idx != None:
                rover_pos = torch.index_select(input=rover_pos, dim=0, index=env_idx)
        return rover_pos


    def get_rovers_vel(self, to_tensor=False, mode='3d', env_idx=None):
        rovers_quat = self.get_rovers_quat(to_tensor=True, env_idx=env_idx)
        inv_base_quat = inv_quat(rovers_quat)
        linear_vel= [] 
        angular_vel = []
        for agent_idx in range(self.num_rovers):
            linear_vel.append(transform_by_quat(self.rovers[agent_idx].agent.get_vel(), inv_base_quat[:,agent_idx,:]))
            angular_vel.append(self.rovers[agent_idx].agent.get_ang()) 
           # angular_vel.append(transform_by_quat(self.rovers[agent_idx].agent.get_ang(), inv_base_quat[:,agent_idx,:])) 
        # for agent_idx in range(self.num_rovers):
        #     linear_vel.append(self.rovers[agent_idx].agent.get_vel())
        #     angular_vel.append(self.rovers[agent_idx].agent.get_ang())
        vel = [linear_vel,angular_vel]
        if to_tensor:
            linear_vel = torch.stack(linear_vel, dim=0)
            angular_vel = torch.stack(angular_vel, dim=0)
            linear_vel.transpose_(0, 1)
            angular_vel.transpose_(0, 1)
            if mode == '2d':
                linear_vel = linear_vel[..., :2]
                angular_vel = angular_vel[..., 2:] #Done this way to keep the same dimensions
            vel = torch.cat([linear_vel, angular_vel], dim=2)
            if env_idx != None:
                vel = torch.index_select(input=vel, dim=0, index=env_idx)
        return vel
    
    def get_rovers_quat(self, to_tensor=False, env_idx=None):
        quats = []
        for agent_idx in range(self.num_rovers):
            quats.append(self.rovers[agent_idx].agent.get_quat())
        if to_tensor:
            quats = torch.stack(quats, dim=0)
            quats.transpose_(0, 1)
            if env_idx != None:
                quats = torch.index_select(input=quats, dim=0, index=env_idx)
        return quats
    
    def get_rovers_heading(self):
        quat = self.get_rovers_quat(to_tensor=True)

        w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        
        heading = torch.atan2(siny_cosp, cosy_cosp).reshape(self.num_envs, self.num_rovers,-1)
        return heading


    def update_vel(self, vel, env_idx=None):
        if env_idx != None: 
            vel = vel[env_idx]

        env_idx = self.envs_idx if env_idx == None else env_idx

        rovers_wheel_vel = ROVER_BASE.get_wheel_velocities(vel)
        for agent_idx in range(self.num_rovers):
            #self.rovers[agent_idx].agent.control_dofs_velocity(
            self.rovers[agent_idx].agent.set_dofs_velocity(
                    rovers_wheel_vel[:,agent_idx,:], 
                    dofs_idx_local=self.rovers[agent_idx].dofs_idx,
                    envs_idx=env_idx
            )

    def get_communication_graph(self, comm_probability=COMM_PROBABILITY,  env_idx=None, probabilistic_mode=False):
        distances = self.get_rover_2_rover_distance(env_idx=env_idx, use_radii=False, mode='2d')

        # First filter by communication radius
        in_comm_radius_mask = distances <= self.COMM_RADIUS

        communication_state = in_comm_radius_mask

        if probabilistic_mode:
            # Then apply probabilistic selection
            probability_tensor = torch.full_like(distances, comm_probability, device=gs.device, dtype=gs.tc_float)
            probabilistic_mask = torch.bernoulli(probability_tensor).bool()

            # Combine masks: within radius AND probabilistic selection
            communication_state = in_comm_radius_mask & probabilistic_mask
        
        identity_mask = torch.eye(self.num_rovers, dtype=torch.bool, device=gs.device)
  
        communication_state = torch.where(
            identity_mask,
            torch.tensor(False, dtype=torch.bool, device=gs.device),
            communication_state
        )
        
        if env_idx != None:
            communication_state = communication_state[env_idx]
       
        return communication_state

    def get_rover_2_rover_distance(self,use_radii=False, env_idx=None, mode='3d'):
        rover_positions=self.get_rovers_pos(to_tensor=True, mode=mode)
        rovers_1_expanded = rover_positions.unsqueeze(2)
        rovers_2_expanded = rover_positions.unsqueeze(1)
        difference = rovers_1_expanded - rovers_2_expanded
        distance = torch.linalg.norm(difference, dim=-1)

        identity_mask = torch.eye(self.num_rovers, dtype=torch.bool, device=gs.device)
  
        distance = torch.where(
            identity_mask,
            torch.tensor(float('inf'), dtype=gs.tc_float, device=gs.device),
            distance
        )

        if use_radii:
            radii_transposed = self.ROVERS_RADII.transpose(1,2)
            min_separation_required = self.ROVERS_RADII + radii_transposed
            distance = distance - min_separation_required


        if env_idx != None:
            distance = distance[env_idx]
        
        return distance

    def get_rovers_formation_center(self, env_idx=None, init=False):
        if init: 
            agents_pos = self.positions
        else:
            agents_pos = self.get_rovers_pos(to_tensor=True, mode='3d', env_idx=env_idx)
        formation_center = torch.mean(agents_pos, dim=1)
        return formation_center
    