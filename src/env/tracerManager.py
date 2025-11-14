from env.tracer.tracer import Tracer
import torch
import genesis as gs
import math
import numpy as np

class TracerManager():
    def __init__(self,scene, cloth_info, num_tracers):
        self.tracers = []
        self.info = {}
        # self.info["num_tracers"] = num_tracers if num_tracers >= 4 else 4
        self.info["num_tracers"] = num_tracers
        self.info["cloth_info"] = cloth_info 
        self._generate_tracers(scene)
    
    def _generate_tracers(self, scene):
        position = self._get_init_position()
        for i in range(self.info["num_tracers"]):
            self.tracers.append(Tracer(scene, position))


    def _get_init_position(self):
        return (-2.63,0)


    # def _get_cloth_corners_position(self):
    #     # cloth_pos = self.info["cloth_info"]["position"]
    #     # cloth_dim_half = self.info["cloth_info"]["scaled_dim"]/2

    #     # tracers_pos = []
    #     # for i in range(self.info["num_tracers"]):
    #     #     tracers_pos[i,:] = (cloth_dim_half)


    #     #     torch.cat((self.cloth_info['scaled_dim'] / 2, torch.tensor([tracer_z_starting_value], device=gs.device, dtype=gs.tc_float)))



    #     cloth_pos = self.info["cloth_info"]["position"]
    #     cloth_dim_half = self.info["cloth_info"]["scaled_dim"]/2 # Half dimensions [hx, hy, hz]
    #     num_tracers = self.info["num_tracers"]
    #     robot_dim = Tracer.dim  # Assumed variable for robot size (e.g., 0.1)

    #     tracers_pos = [] # We'll build a list of positions first

    #     # --- 1. Define the 4 Corners ---
    #     # The corners are relative to the center position (x, y) and half-dimensions (hx, hy)
    #     hx = cloth_dim_half[0]
    #     hy = cloth_dim_half[1]
    #     hz = cloth_pos[2] # Use the rectangle's Z-height

    #     corner_offsets = np.array([
    #         [ hx,  hy, hz], # Top-Right
    #         [-hx,  hy, hz], # Top-Left
    #         [-hx, -hy, hz], # Bottom-Left
    #         [ hx, -hy, hz]  # Bottom-Right
    #     ])

    #     # Calculate the absolute corner positions
    #     corner_positions = cloth_pos + corner_offsets

    #     # Add the first 4 robots (if available) to the corners
    #     if num_tracers >= 4:
    #         tracers_pos.extend(corner_positions.tolist())
    #     else:
    #         # If fewer than 4, just place them on the available corners
    #         tracers_pos.extend(corner_positions[:num_tracers].tolist())
    #         # Stop here if not enough robots for corners
    #         # (The rest of the logic assumes num_tracers >= 4 for simplicity)
    #         # You would return the positions here if num_tracers < 4

    #     # --- 2. Define Edges and Available Space ---
    #     # Edge lengths: The corners already occupy robot_dim space.
    #     edge_lengths = [2 * hx, 2 * hy, 2 * hx, 2 * hy] # Right, Top, Left, Bottom edges

    #     # Available space for *new* robots on each edge (distance between corner robots)
    #     # The total space available for robots on the edge is (Edge_Length - 2 * robot_dim/2)
    #     available_lengths = [L - robot_dim for L in edge_lengths]

    #     # Calculate max robots that can be added to each edge
    #     # Spacing is (robot_dim + spacing_between)
    #     max_addable_per_edge = []
    #     for L_avail in available_lengths:
    #         # L_avail / (robot_dim + minimum_spacing) -> If you need minimum spacing
    #         # For *perfect* even spacing, we just need to know how many slots are possible.
    #         # L_avail is the distance, and each robot takes up 'robot_dim'.
    #         # A single space divides L_avail into N+1 segments, where N is the number of added robots.
    #         # Since we need a space (robot_dim) between robots, we look at L_avail / robot_dim.
    #         max_addable = math.floor(L_avail / (robot_dim))
    #         max_addable_per_edge.append(max_addable)

    #     # Total robots remaining to place
    #     robots_remaining = num_tracers - len(tracers_pos)

    #     # --- 3. Place Remaining Robots Evenly ---
    #     if robots_remaining > 0:
            
    #         # Define Edge Vectors and Starting Positions (Corner to Corner)
    #         # The edges go in a loop: 0->1, 1->2, 2->3, 3->0
    #         edges = [
    #             (corner_positions[3], corner_positions[0]), # Right Edge (Bottom-R to Top-R)
    #             (corner_positions[0], corner_positions[1]), # Top Edge (Top-R to Top-L)
    #             (corner_positions[1], corner_positions[2]), # Left Edge (Top-L to Bottom-L)
    #             (corner_positions[2], corner_positions[3])  # Bottom Edge (Bottom-L to Bottom-R)
    #         ]
            
    #         # Calculate the number of new robots to place on each edge
    #         num_to_add = [0, 0, 0, 0] # Start with 0 for each of the 4 edges
            
    #         # Distribute the remaining robots evenly and alternating
    #         current_edge_index = 0
    #         while robots_remaining > 0:
    #             # Check if the current edge can take another robot (max robots haven't been reached)
    #             if num_to_add[current_edge_index] < max_addable_per_edge[current_edge_index]:
    #                 num_to_add[current_edge_index] += 1
    #                 robots_remaining -= 1
                
    #             # Move to the next edge in the loop (0 -> 1 -> 2 -> 3 -> 0)
    #             current_edge_index = (current_edge_index + 1) % 4

    #         # Now, place the calculated number of robots on each edge
    #         for i in range(4): # Loop through the 4 edges
                
    #             # Edge i: starts at 'start_corner', ends at 'end_corner'
    #             start_corner, end_corner = edges[i]
    #             N = num_to_add[i]
                
    #             if N > 0:
    #                 # The edge vector points from the start corner to the end corner
    #                 edge_vector = end_corner - start_corner
                    
    #                 # The total number of segments is N + 1 (the space between corner robot and new robots)
    #                 # The total distance is Edge_Length (2*hx or 2*hy)
    #                 # We want to divide the space *between* the corner robots (available_lengths[i])
                    
    #                 # Distance between center of added robots, plus corner robot centers
    #                 # Total positions = N (new robots) + 2 (corner robots)
    #                 total_slots = N + 1
                    
    #                 # The step size between the robots (center to center)
    #                 # Total distance is the edge length
    #                 step_size = edge_lengths[i] / total_slots 

    #                 # Normalise the edge vector to get direction
    #                 direction_unit_vector = edge_vector / np.linalg.norm(edge_vector)
                    
    #                 # Start position for the first added robot
    #                 # Start: corner_position + (robot_dim / 2) * direction_unit_vector
    #                 start_offset = (robot_dim / 2.0)
                    
    #                 for j in range(1, total_slots): # j = 1, 2, ..., N
    #                     # The position of the new robot is:
    #                     # Start Corner + (j * step_size) * direction_unit_vector
                        
    #                     new_pos = start_corner + j * step_size * direction_unit_vector
                        
    #                     tracers_pos.append(new_pos.tolist())


    #     # --- 4. Final Output ---
    #     # Convert the list of positions back to a NumPy array for use
    #     final_tracers_pos = np.array(tracers_pos)

















# def _add_tracers(self): #TODO: make it so it automatically set 4 robots in the corners and the rest according to the distance between robots

    #     self.tracer_info = {}

    #     tracer_z_starting_value = 0.15
    #     self.tracers = []
    #     # self.rl_cfg['n_agents'] = self.rl_cfg['n_agents'] if self.rl_cfg['n_agents'] >= 4 else 4

    #     self.tracer_info["num"] = self.rl_cfg['n_agents']

    #     tracers_pos = torch.zeros((self.rl_cfg['n_agents'], 3), device=gs.device, dtype=gs.tc_float) 
    #     self.cloth_info['scaled_dim'] 
    #     tracers_pos[0,:] = torch.cat((self.cloth_info['scaled_dim'] / 2, torch.tensor([tracer_z_starting_value], device=gs.device, dtype=gs.tc_float)))
    #     # tracers_pos[1,:] = torch.cat((-self.cloth_info['scaled_dim'][0].unsqueeze(dim=-1)/2, self.cloth_info['scaled_dim'][1].unsqueeze(dim=-1)/2,torch.tensor([tracer_z_starting_value], device=gs.device, dtype=gs.tc_float)))
    #     # tracers_pos[2,:] = torch.cat((-self.cloth_info['scaled_dim'][0].unsqueeze(dim=-1)/2, -self.cloth_info['scaled_dim'][1].unsqueeze(dim=-1)/2,torch.tensor([tracer_z_starting_value], device=gs.device, dtype=gs.tc_float)))
    #     # tracers_pos[3,:] = torch.cat((self.cloth_info['scaled_dim'][0].unsqueeze(dim=-1)/2, -self.cloth_info['scaled_dim'][1].unsqueeze(dim=-1)/2,torch.tensor([tracer_z_starting_value], device=gs.device, dtype=gs.tc_float)))

    #     self.tracers.append(self.scene.add_entity(gs.morphs.URDF(file="env/urdf/tracer/tracer_w0_dae_4_wheels.urdf",
    #                                                                 links_to_keep=['sphere_sheet_holder_link'],
    #                                                         pos   = tracers_pos[0,:].cpu(),
    #                                                         euler = (0, 0, 0),
    #                                                         decompose_robot_error_threshold=0.4,
    #                                                         decimate_aggressiveness=2,)
    #                                         ))
        
    #     # self.tracers.append(self.scene.add_entity(gs.morphs.URDF(file="env/urdf/tracer/tracer_w0_dae_4_wheels.urdf",
    #     #                                                     links_to_keep=['sphere_sheet_holder_link'],
    #     #                                                     pos   = tracers_pos[1,:].cpu(),
    #     #                                                     euler = (0, 0, 0),
    #     #                                                     decompose_robot_error_threshold=0.4,
    #     #                                                     decimate_aggressiveness=2,)
    #     #                                     ))
        
    #     # self.tracers.append(self.scene.add_entity(gs.morphs.URDF(file="env/urdf/tracer/tracer_w0_dae_4_wheels.urdf",
    #     #                                                          links_to_keep=['sphere_sheet_holder_link'],
    #     #                                                     pos   = tracers_pos[2,:].cpu(),
    #     #                                                     euler = (0, 0, 0),
    #     #                                                     decompose_robot_error_threshold=0.4,
    #     #                                                     decimate_aggressiveness=2,)
    #     #                                     ))
        
    #     # self.tracers.append(self.scene.add_entity(gs.morphs.URDF(file="env/urdf/tracer/tracer_w0_dae_4_wheels.urdf",
    #     #                                                          links_to_keep=['sphere_sheet_holder_link'],
    #     #                                                     pos   = tracers_pos[3,:].cpu(),
    #     #                                                     euler = (0, 0, 0),
    #     #                                                     decompose_robot_error_threshold=0.4,
    #     #                                                     decimate_aggressiveness=2,)
    #     #                                     ))
        
    #     # self.tracer_jnt_names = ['left_wheel',  'right_wheel', 'fl_castor_wheel', 'fr_castor_wheel', 'rr_castor_wheel', 'rl_castor_wheel', 'fl_wheel', 'fr_wheel', 'rr_wheel', 'rl_wheel']
        
    #     self.tracer_jnt_names = ['fl_wheel',
    #                             'fr_wheel',
    #                             'rr_wheel',
    #                             'rl_wheel'
    #                             ]

    #     self.tracers_dofs_idx = []
    #     for agent in range(self.rl_cfg['n_agents']):
    #         self.tracers_dofs_idx.append([self.tracers[agent].get_joint(name).dof_idx_local for name in self.tracer_jnt_names])