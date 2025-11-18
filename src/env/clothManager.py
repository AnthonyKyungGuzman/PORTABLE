
import torch
import genesis as gs



class ClothManager():
    z_starting_value = 1.2675 #distance to reach the tracers grip
    dim = [0.5, 0.5] #TODO: get the dimension from .obj

    def __init__(self, scene, entities_cfg, display=True, position=(0.0,0.0)): 
        self.info= {}
        self.info['dim'] = torch.tensor( self.dim + [self.z_starting_value] , device=gs.device, dtype=gs.tc_float) 
        scale_val = float(entities_cfg['cloth']['scale'][0] + (entities_cfg['cloth']['scale'][1] - entities_cfg['cloth']['scale'][0]) * torch.rand(entities_cfg['cloth']['n_cloths'])) #getting random scale value 
        self.info['scale'] = (scale_val, scale_val,1) #using same value to scale x and y
        self.info['rho'] = float(entities_cfg['cloth']['rho'] * torch.rand(entities_cfg['cloth']['n_cloths']))
        self.info['scaled_dim'] = self.info['dim']*torch.tensor(self.info['scale'])
        self.info['position'] = (position[0], position[1], self.z_starting_value ) 
        # self.info['velocity'] = torch.tensor([0,0,0], device=gs.device, dtype=gs.tc_float)
        # self.info['prev_position'] = torch.tensor([position[0], position[1], self.z_starting_value], device=gs.device, dtype=gs.tc_float)

        self.info['corner_particle_pos'] = None
        self.info['prev_corner_particle_pos'] = None
        self.info['closest_particle_idx'] = None
        self.info['n_envs'] = None

        if display:
            self.cloth_entity = scene.add_entity(material=gs.materials.PBD.Cloth(rho=5,#self.info['rho'],
                                                                                 static_friction=0.08,
                                                                                 kinetic_friction=0.1,
                                                                                 stretch_compliance=0.01,
                                                                                 bending_compliance=0.01,
                                                                                 stretch_relaxation= 1,
                                                                                 bending_relaxation=0.9,
                                                                                 air_resistance=0), #,bending_compliance=5,,stretch_relaxation= 0.1,stretch_compliance=0.1  
                                                        morph=gs.morphs.Mesh(
                                                            file='meshes/cloth.obj',
                                                            scale=self.info['scale'],
                                                            pos= self.info['position'],
                                                            euler=(0.0, 0, 0.0),
                                                        ),
                                                        surface=gs.surfaces.Default(
                                                                color=(0.1725, 0.3725, 0.2039, 1.0),
                                                                vis_mode='visual',
                                                                )
                                                        )
            # self.cloth_entity = scene.add_entity(material=gs.materials.PBD.Cloth(rho=5,                                                                        
            #                                                                      static_friction=0.08,
            #                                                                      kinetic_friction=0.1,
            #                                                                      stretch_compliance=0.01,
            #                                                                      bending_compliance=0.01,
            #                                                                      stretch_relaxation= 1,
            #                                                                      bending_relaxation=1,
            #                                                                      air_resistance=0),
            #                                             morph=gs.morphs.Mesh(
            #                                                 file='meshes/cloth.obj',
            #                                                 scale=self.info['scale'],
            #                                                 pos= self.info['position'],
            #                                                 euler=(0.0, 0.0, 0.0),
            #                                             ),
            #                                             surface=gs.surfaces.Default(
            #                                                     color=(0.1725, 0.3725, 0.2039, 1.0),
            #                                                     vis_mode='visual',
            #                                                     )
            #                                             )

            #good params 
            # rho=5, #self.info['rho'],
            #  static_friction=0.08,
            #  kinetic_friction=0.1,
            #  stretch_compliance=0.01,
            #  bending_compliance=0.01,
            #  stretch_relaxation= 1,
            #  bending_relaxation=0.9,
            #  air_resistance=0),
            
    #          rho: float, optional
    #     The density of the cloth. Default is 4.0.
    #     Note that this is kg/m^2, not kg/m^3, as cloth is a 2D material, so the entity mass will be calculated as rho * surface_area.
    # static_friction: float, optional
    #     Static friction coefficient. Represents the resistance to the start of sliding motion between two contacting particles.
    #     In collision resolution, it determines how much tangential force can be applied before sliding begins. Default is 0.15.
    # kinetic_friction: float, optional
    #     Kinetic (Dynamic) Friction Coefficient. Represents the resistance during sliding motion between two contacting particles.
    #     Applied when particles are already sliding; limits the tangential force to simulate energy loss due to friction. Default is 0.0.
    # stretch_compliance: float, optional
    #     The stretch compliance (m/N). Controls the softness of the stretch constraint between particles.
    #     Low values correspond to very stiff; enforces near-constant distance. High values correspond to softer response; more stretch allowed. Default is 0.0.
    # bending_compliance: float, optional
    #     The bending compliance (rad/N). Controls how easily the material bends (e.g., at the fold of a cloth or edge of a soft body).
    #     Appears in inner edge constraints, determining how strongly the shape resists changes in angle. Default is 0.0.
    # stretch_relaxation: float, optional
    #     The stretch relaxation of the cloth. Smaller value weakens the stretch constraint. Default is 0.3.
    # bending_relaxation: float, optional
    #     The bending relaxation of the cloth. Smaller value weakens the bending constraint. Default is 0.1.
    # air_resistance: float, optional
    #     The air resistance of the cloth. Damping force due to air drag. Default is 1e-3.

    # rho=2.5,
    #                                                                              static_friction=0.08,
    #                                                                              kinetic_friction=0.1,
    #                                                                              stretch_compliance=0.01,
    #                                                                              bending_compliance=0.01,
    #                                                                              stretch_relaxation= 1,
    #                                                                              bending_relaxation=1,
    #                                                                              air_resistance=0),

            
    def fix_cloth_to_rovers(self, tracer_mngr): #genesis sim not working as it should
        for agent_idx in range(tracer_mngr.info["num_tracers"]):
            sphere_link_id = tracer_mngr.tracers[agent_idx].agent.get_link('sphere_sheet_holder_link')
            self.cloth_entity.fix_particles_to_link(sphere_link_id.idx_local, particles_idx_local=self.info['closest_particle_idx'][agent_idx])
        
    def get_cloth_closest_particle_to_robot_sphere(self,tracer_mngr):
        self.info['closest_particle_idx'] = []
        tracers_pos = self._get_tracers_pos(tracer_mngr)
        self.info['n_envs'] = tracers_pos[0].shape[0] if len(tracers_pos[0].shape) > 1 else 1
        self.info['corner_particle_pos'] = tracers_pos
        self.info['prev_corner_particle_pos'] = tracers_pos
        for agent_idx in range(tracer_mngr.info["num_tracers"]):
            self.info['closest_particle_idx'].append(self.cloth_entity.find_closest_particle(tracers_pos[agent_idx]).unsqueeze(1))

    def update_position_2(self,tracer_mngr):
        self.info['corner_particle_pos'] = self._get_tracers_pos(tracer_mngr)

        current_corners = torch.stack(self.info['corner_particle_pos']).transpose(0, 1)
        prev_corners = torch.stack(self.info['prev_corner_particle_pos']).transpose(0, 1)

        current_center = torch.mean(current_corners, dim=1, keepdim=True)
        prev_center = torch.mean(prev_corners, dim=1, keepdim=True)

        translation_vector = (current_center - prev_center)
        
        particles_pos = self.cloth_entity.get_particles_pos()
        if self.info['n_envs'] == 1:
            translation_vector = translation_vector.transpose(0,1)
        new_all_particles_pos = particles_pos + translation_vector

        self.cloth_entity.set_particles_pos(new_all_particles_pos)

        # max_vel = 10
        
        # particles_vel = self.cloth_entity.get_particles_vel()
        # particles_vel_clamped = torch.clamp(particles_vel, min=-max_vel, max=max_vel)
        # self.cloth_entity.set_particles_vel(particles_vel_clamped)

        self.info['prev_corner_particle_pos'] = self.info['corner_particle_pos']

        for agent_idx in range(tracer_mngr.info["num_tracers"]):
            self.cloth_entity.set_particles_pos(self.info['corner_particle_pos'][agent_idx],particles_idx_local=self.info['closest_particle_idx'][agent_idx])
            

    def update_position(self,tracer_mngr, init=False, move=False):
        self.info['corner_particle_pos'] = self._get_tracers_pos(tracer_mngr)

        if move:
            particles_pos = self.cloth_entity.get_particles_pos()

            if self.info['n_envs'] == 1:
                prev_corner_particle_pos_center = torch.mean(torch.stack(self.info['prev_corner_particle_pos']), dim=0) 
                corner_particle_pos_center = torch.mean(torch.stack(self.info['corner_particle_pos']), dim=0)
            else:
                prev_corner_particle_pos_center = torch.mean(torch.stack(self.info['prev_corner_particle_pos']).transpose(0,1), dim=1) 
                corner_particle_pos_center = torch.mean(torch.stack(self.info['corner_particle_pos']).transpose(0,1) , dim=1)

            translation_vector = corner_particle_pos_center - prev_corner_particle_pos_center

            translation_vector_reshaped = translation_vector.unsqueeze(1)

            if self.info['n_envs'] == 1:
                P_centered = torch.stack(self.info['prev_corner_particle_pos']) - prev_corner_particle_pos_center.unsqueeze(0)
                Q_centered = torch.stack(self.info['corner_particle_pos']) - corner_particle_pos_center.unsqueeze(0)
            else:
                P_centered = torch.stack(self.info['prev_corner_particle_pos']).transpose(0,1) - prev_corner_particle_pos_center.unsqueeze(1)
                Q_centered = torch.stack(self.info['corner_particle_pos']).transpose(0,1) - corner_particle_pos_center.unsqueeze(1)

            # Compute the covariance matrix H for each environment in the batch:
            # H = P.T @ Q (Batched matrix multiplication)
            # H shape: [num_envs, 3, 3]
            # torch.transpose(P_centered, 1, 2) makes P_centered shape [num_envs, 3, 4]
            if self.info['n_envs'] == 1:
                H = torch.matmul(torch.transpose(P_centered, 0, 1), Q_centered)
            else:
                H = torch.matmul(torch.transpose(P_centered, 1, 2), Q_centered)

            # Perform Batched SVD on H
            # U, S, V = torch.svd(H) 
            # Note: For versions of PyTorch >= 1.10, torch.linalg.svd is preferred
            U, S, Vh = torch.linalg.svd(H) # Vh is the Hermitian transpose (conjugate transpose) of V
            if self.info['n_envs'] == 1:
                V = Vh.transpose(-1, 0) 
            else:
                V = Vh.transpose(-2, -1) # Get V from Vh (V = Vh.T for real numbers)

            # Calculate the rotation matrix R = V @ U.T (Batched matmul)
            # R shape: [num_envs, 3, 3]
            if self.info['n_envs'] == 1:
                R = torch.matmul(V, torch.transpose(U, 0, 1))
            else:
                R = torch.matmul(V, torch.transpose(U, 1, 2))
        

            # Special Reflection Case (Ensuring a Rotation, not a Reflection)
            # The determinant of a pure rotation matrix should be +1. If it's -1, it's a reflection.
            # We correct the reflection by flipping the sign of the last column of V.
            determinant = torch.det(R)
            is_reflection = determinant < 0

            if torch.any(is_reflection):
                # Create a diagonal correction matrix D (Shape: [num_envs, 3, 3])
                if self.info['n_envs'] == 1:
                    D = torch.eye(3, device=gs.device, dtype=gs.tc_float).repeat(1, 1)
                else:
                    D = torch.eye(3, device=gs.device, dtype=gs.tc_float).repeat(self.info['n_envs'] , 1, 1)
                
                # Set the bottom-right element (D[..., 2, 2]) to -1 for the reflected environments
                D[is_reflection, 2, 2] = -1.0
                
                # Recalculate R with the reflection correction: R = V @ D @ U.T
                R = torch.matmul(V, D)
                if self.info['n_envs'] == 1:
                    R = torch.matmul(R, torch.transpose(U, 0, 1))
                else:
                    R = torch.matmul(R, torch.transpose(U, 1, 2))

            rotation_matrices = R

            # 1. Shift all particles so the old center is at the origin
            # particles_centered shape: [num_envs, N, 3]
            if self.info['n_envs'] == 1:
                particles_centered = particles_pos - prev_corner_particle_pos_center.unsqueeze(0)
            else:
                particles_centered = particles_pos - prev_corner_particle_pos_center.unsqueeze(1)

            # 2. Rotate all centered particles: 
            # This is a batched matrix multiplication: [num_envs, N, 3] @ [num_envs, 3, 3] -> [num_envs, N, 3]
            # Note the order: Rotation matrix (R) multiplies the vector on the right.
            # PyTorch's matmul (or @) handles the batch dimensions correctly.
            particles_rotated = torch.matmul(particles_centered, rotation_matrices)

            # 3. Shift the rotated particles to the new center location
            # new_all_particles_pos shape: [num_envs, N, 3]
            if self.info['n_envs'] == 1:
                new_all_particles_pos = particles_rotated + corner_particle_pos_center.unsqueeze(0)        
            else:
                new_all_particles_pos = particles_rotated + corner_particle_pos_center.unsqueeze(1)

            self.cloth_entity.set_particles_pos(new_all_particles_pos)

       
            max_vel = 5
            
            particles_vel = self.cloth_entity.get_particles_vel()
            particles_vel_clamped = torch.clamp(particles_vel, min=-max_vel, max=max_vel)
            self.cloth_entity.set_particles_vel(particles_vel_clamped)

        for agent_idx in range(tracer_mngr.info["num_tracers"]):
            if self.info['n_envs'] == 1:
                self.cloth_entity.set_particles_pos(self.info['corner_particle_pos'][agent_idx],particles_idx_local=self.info['closest_particle_idx'][agent_idx])
            else:
                self.cloth_entity.set_particles_pos(self.info['corner_particle_pos'][agent_idx],particles_idx_local=self.info['closest_particle_idx'][agent_idx])

        self.info['prev_corner_particle_pos'] = self.info['corner_particle_pos']



    def fix_cloth_particles(self,tracer_mngr): #DEBUG
        for agent_idx in range(tracer_mngr.info["num_tracers"]):
            self.cloth_entity.fix_particles(particles_idx_local=self.info['closest_particle_idx'][agent_idx])

    def release_cloth_particles(self,tracer_mngr): #DEBUG
        for agent_idx in range(tracer_mngr.info["num_tracers"]):
            self.cloth_entity.release_particle(particles_idx_local=self.info['closest_particle_idx'][agent_idx])

    def _get_tracers_pos(self, tracer_mngr):
        tracer_pos= [] 
        for agent_idx in range(tracer_mngr.info["num_tracers"]):
            sphere_link_id = tracer_mngr.tracers[agent_idx].agent.get_link('sphere_sheet_holder_link')
            tracer_pos.append(torch.tensor(tracer_mngr.tracers[agent_idx].agent.get_links_pos(links_idx_local=sphere_link_id.idx_local).cpu().squeeze().numpy(),device=gs.device, dtype=gs.tc_float))
        return tracer_pos
    
    def move_particles(self, tracer_mngr):
        self.info['corner_particle_pos'] = self._get_tracers_pos(tracer_mngr)
        for agent_idx in range(tracer_mngr.info["num_tracers"]):
            self.cloth_entity.set_particles_pos(self.info['corner_particle_pos'][agent_idx],particles_idx_local=self.info['closest_particle_idx'][agent_idx])
        
        # if init:
        #     max_vel = 1    
        #     particles_vel = self.cloth_entity.get_particles_vel()
        #     particles_vel_clamped = torch.clamp(particles_vel, min=-max_vel, max=max_vel)
        #     self.cloth_entity.set_particles_vel(particles_vel_clamped)

    def update_motion(self, tracer_mng):
        self.release_cloth_particles(tracer_mngr=tracer_mng)
        self.move_particles(tracer_mngr=tracer_mng)
        self.fix_cloth_particles(tracer_mngr=tracer_mng)
