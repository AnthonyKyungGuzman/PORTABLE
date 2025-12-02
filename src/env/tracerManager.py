from env.tracer.tracer import Tracer
import torch
import genesis as gs
import math
import numpy as np

class TracerManager():
    min_separation = 0.2 #minimum space between tracers
    COMM_PROBABILITY = 0.5
    COMM_RADIUS = 1.0 # Communication radius

    def __init__(self,scene, cloth_info, logger, num_tracers, num_envs, comm_radius=COMM_RADIUS):
        self.tracers = []
        self.info = {}
        self.info["num_tracers"] = num_tracers
        self.info["cloth_info"] = cloth_info 
        self.info["num_envs"] = num_envs
        self.info["envs_idx"] = torch.arange(self.info["num_envs"],device=gs.device, dtype=gs.tc_float)
        self._generate_tracers(scene, logger)
        self.COMM_RADIUS = comm_radius
        self.TRACERS_RADII = torch.full((self.info["num_envs"],self.info["num_tracers"],1),Tracer.radius,device=gs.device,dtype=gs.tc_float)
    
    def _generate_tracers(self, scene, logger):
        positions = self._get_tracers_init_position(logger)
        self.info["num_tracers"] = len(positions)
        self.info["positions"] = positions
        self.positions = torch.tensor(np.repeat(self.info["positions"][np.newaxis, :, :], self.info["num_envs"], axis=0),device=gs.device,dtype=gs.tc_float)
        for i in range(self.info["num_tracers"]):
            self.tracers.append(Tracer(scene, positions[i]))
     
    def _get_tracers_init_position(self,logger):
        tracers_pos = []
        cloth_pos = self.info["cloth_info"]["position"][0:2]
        cloth_dim_half = self.info["cloth_info"]["scaled_dim"].cpu().numpy()/2 
        num_tracers = self.info["num_tracers"]
        robot_dim = Tracer.dim[0:2]  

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

        if num_tracers >= 4:
            tracers_pos.extend(corner_positions.tolist())
        else:
            # If fewer than 4, placing on the available corners
            tracers_pos.extend(corner_positions[:num_tracers].tolist())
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
        robots_remaining = num_tracers - len(tracers_pos)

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
                    logger.warning(f"\U000026A0 NUMBER OF ROBOTS EXCEED THE ALLOWED ONE, CONTINUING WITH {num_tracers-robots_remaining} FROM {num_tracers}")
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
                        tracers_pos.append(new_pos.tolist())
        # --- 4. Final Output ---
        # Convert the list of positions back to a NumPy array for use
        return np.hstack([np.array(tracers_pos), np.array(Tracer.z_starting_value).repeat(len(tracers_pos),axis=0)[:,None]]) #concatenate z value
    
    def reset_tracers(self,env_idx=None):
        self._reset_tracers_vel(env_idx)
        self._reset_tracers_pos(env_idx)
        
    
    def _reset_tracers_pos(self,env_idx=None):
        init_position = self.positions.clone()
        init_orientation = torch.zeros((self.info["num_envs"],self.info["num_tracers"], 4),device=gs.device, dtype=gs.tc_float)
        init_orientation[:,:,0] = 1
        if env_idx != None: 
            init_position = init_position[env_idx]
            init_orientation = init_orientation[env_idx]

        env_idx = self.info["envs_idx"] if env_idx == None else env_idx
                
        for agent_idx in range(self.info["num_tracers"]):
            self.tracers[agent_idx].agent.set_pos(init_position[:,agent_idx,:],envs_idx=env_idx, zero_velocity=True)
            self.tracers[agent_idx].agent.set_quat(init_orientation[:,agent_idx,:],envs_idx=env_idx, zero_velocity=True)

    def _reset_tracers_vel(self,env_idx=None):
        vel = torch.zeros((self.info["num_envs"], self.info["num_tracers"], 2),device=gs.device, dtype=gs.tc_float)
        self.update_vel(vel,env_idx)

    
    def get_tracers_pos(self, to_tensor=False, mode='3d', env_idx=None):
        tracer_pos= [] 
        for agent_idx in range(self.info["num_tracers"]):
            sphere_link_id = self.tracers[agent_idx].agent.get_link('sphere_sheet_holder_link')
            tracer_pos.append(torch.tensor(self.tracers[agent_idx].agent.get_links_pos(links_idx_local=sphere_link_id.idx_local).cpu().squeeze().numpy(),device=gs.device, dtype=gs.tc_float))
        if to_tensor:
            tracer_pos = torch.stack(tracer_pos, dim=0)
            if self.info["num_envs"] == 1:
                tracer_pos.unsqueeze_(0)
            else:
                tracer_pos.transpose_(0, 1)
            if mode == '2d':
                tracer_pos = tracer_pos[..., :2]
            if env_idx != None:
                tracer_pos = torch.index_select(input=tracer_pos, dim=0, index=env_idx)
        return tracer_pos
    
    def get_tracers_vel(self, to_tensor=False, mode='3d', env_idx=None):
        linear_vel= [] 
        angular_vel = []
        for agent_idx in range(self.info["num_tracers"]):
            linear_vel.append(self.tracers[agent_idx].agent.get_vel())
            angular_vel.append(self.tracers[agent_idx].agent.get_ang())
        vel = [linear_vel,angular_vel]
        if to_tensor:
            linear_vel = torch.stack(linear_vel, dim=0)
            angular_vel = torch.stack(angular_vel, dim=0)
            linear_vel.transpose_(0, 1)
            angular_vel.transpose_(0, 1)
            if mode == '2d':
                linear_vel = linear_vel[..., :2]
                angular_vel = angular_vel[..., 2:]
                angular_vel = angular_vel.repeat(1, 1, 2) # repeat z angular vel to match dimensions
            vel = torch.cat([linear_vel, angular_vel], dim=2)
            if env_idx != None:
                vel = torch.index_select(input=vel, dim=0, index=env_idx)
        return vel

    def _calc_batched_wheel_velocites(self, vel):
        linear_vel, angular_vel = vel[:,:,0], vel[:,:,1]
        right_vel = linear_vel + (angular_vel*Tracer.WHEEL_FACTOR)
        left_vel =  linear_vel - (angular_vel*Tracer.WHEEL_FACTOR)

        return torch.stack([left_vel,left_vel,right_vel,right_vel],dim=-1)

    def update_vel(self, vel, env_idx=None):
        if env_idx != None: 
            vel = vel[env_idx]
        
        env_idx = self.info["envs_idx"]  if env_idx == None else env_idx

        batched_vel = self._calc_batched_wheel_velocites(vel)
        for agent_idx in range(self.info["num_tracers"]):
            self.tracers[agent_idx].agent.control_dofs_velocity(
                    batched_vel[:,agent_idx,:], 
                    dofs_idx_local=self.tracers[agent_idx].dofs_idx,
                    envs_idx=env_idx
            )

    def get_communication_graph(self, comm_probability=COMM_PROBABILITY,  env_idx=None, probabilistic_mode=False):
        distances = self.get_tracer_2_tracer_distance(env_idx=env_idx, use_radii=False, mode='2d')

        # First filter by communication radius
        in_comm_radius_mask = distances <= self.COMM_RADIUS

        communication_state = in_comm_radius_mask

        if probabilistic_mode:
            # Then apply probabilistic selection
            probability_tensor = torch.full_like(distances, comm_probability, device=gs.device, dtype=gs.tc_float)
            probabilistic_mask = torch.bernoulli(probability_tensor).bool()

            # Combine masks: within radius AND probabilistic selection
            communication_state = in_comm_radius_mask & probabilistic_mask
        
        identity_mask = torch.eye(self.info["num_tracers"], dtype=torch.bool, device=gs.device)
  
        communication_state = torch.where(
            identity_mask,
            torch.tensor(False, dtype=torch.bool, device=gs.device),
            communication_state
        )
        
        if env_idx != None:
            communication_state = communication_state[env_idx]
       
        return communication_state

    def get_tracer_2_tracer_distance(self,use_radii=False, env_idx=None, mode='3d'):
        tracer_positions=self.get_tracers_pos(to_tensor=True, mode=mode)
        rovers_1_expanded = tracer_positions.unsqueeze(2)
        rovers_2_expanded = tracer_positions.unsqueeze(1)
        difference = rovers_1_expanded - rovers_2_expanded
        distance = torch.linalg.norm(difference, dim=-1)

        identity_mask = torch.eye(self.info["num_tracers"], dtype=torch.bool, device=gs.device)
  
        distance = torch.where(
            identity_mask,
            torch.tensor(float('inf'), dtype=gs.tc_float, device=gs.device),
            distance
        )

        if use_radii:
            radii_transposed = self.TRACERS_RADII.transpose(1,2)
            min_separation_required = self.TRACERS_RADII + radii_transposed
            distance = distance - min_separation_required


        if env_idx != None:
            distance = distance[env_idx]
        
        return distance
