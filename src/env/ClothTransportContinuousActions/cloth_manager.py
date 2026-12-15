
import torch
import genesis as gs
from types import SimpleNamespace as SN

class ClothManager():
    Z_INITIAL_VALUE = 1.2675 #distance to reach the tracers grip TODO: Get this height from the Tracer URDF file
    DIM = [0.5, 0.5] #TODO: get the dimension from .obj  

    def __init__(self, scene, entities_cfg, n_envs, display=True, position=(0.0,0.0)): 
        self.info= SN()
        self.info.dim = torch.tensor(self.DIM + [self.Z_INITIAL_VALUE] , device=gs.device, dtype=gs.tc_float) 
        self.info.scale = (entities_cfg.cloth.scale[0], entities_cfg.cloth.scale[1] ,1) #using same value to scale x and y
        self.info.rho = entities_cfg.cloth.rho
        self.info.scaled_dim = self.info.dim*torch.tensor(self.info.scale, device=gs.device)
        self.info.position = (position[0], position[1], self.Z_INITIAL_VALUE) 
        self.info.cloth_bounds = torch.tensor([-self.info.scaled_dim[0]/2, self.info.scaled_dim[0]/2,-self.info.scaled_dim[1]/2, self.info.scaled_dim[1]/2], device=gs.device)
        self.info.cloth_bounds_generalized = [-torch.max(self.info.cloth_bounds), torch.max(self.info.cloth_bounds)] # generalizes bounds to square cloth

        self.n_envs = n_envs
        self.corner_particle_pos = None
        self.prev_corner_particle_pos = None
        self.closest_particle_idx = []
        
        if display:
            self.cloth_entity = scene.add_entity(   material=gs.materials.PBD.Cloth(rho=0.5),
                                                        
                                                
                                                        morph=gs.morphs.Mesh(
                                                            file='meshes/cloth.obj',
                                                            scale=self.info.scale,
                                                            pos= self.info.position,
                                                            euler=(0.0, 0.0, 0.0),
                                                        ),
                                                        surface=gs.surfaces.Default(
                                                                color=(0.1725, 0.3725, 0.2039, 1.0),
                                                                vis_mode='visual',
                                                                )
                                                        )
          
    
    def get_cloth_closest_particle_to_robot_sphere(self, rover_mngr):
        rovers_pos = rover_mngr.get_rovers_sphere_pos()
        self.corner_particle_pos = rovers_pos
        self.prev_corner_particle_pos = rovers_pos
        for agent_idx in range(rover_mngr.get_rovers_num()):
            self.closest_particle_idx.append(self.cloth_entity.find_closest_particle(rovers_pos[agent_idx]).unsqueeze(1))

    def fix_cloth_to_rovers(self, rover_mngr): #genesis sim not working as it should
        for agent_idx in range(rover_mngr.get_rovers_num()):
            sphere_link_id = rover_mngr.rovers[agent_idx].agent.get_link('sphere_sheet_holder_link')
            self.cloth_entity.fix_particles_to_link(link_idx=rover_mngr.rovers[agent_idx].agent.get_link('sphere_sheet_holder_link').idx, #_local,
                                                     particles_idx_local=self.closest_particle_idx[agent_idx])
            
    def set_particles_zero_velocity(self, envs_idx=None):
        particles_idx = [particle for particle in range(self.cloth_entity.n_particles)]
        self.cloth_entity.set_particles_vel(0.0, particles_idx_local=particles_idx, envs_idx=envs_idx)


    def fix_cloth_particles(self,rover_mngr, envs_idx=None): #DEBUG
        for agent_idx in range(rover_mngr.get_rovers_num()):
            self.cloth_entity.fix_particles(particles_idx_local=self.closest_particle_idx[agent_idx], envs_idx=envs_idx)

    def release_cloth_particles(self,rover_mngr, envs_idx=None): #DEBUG
        for agent_idx in range(rover_mngr.get_rovers_num()):
            self.cloth_entity.release_particle(particles_idx_local=self.closest_particle_idx[agent_idx], envs_idx=envs_idx)

    def move_particles(self, rover_mngr, envs_idx=None):
        self.corner_particle_pos = rover_mngr.get_rovers_sphere_pos(to_tensor=True, env_idx=envs_idx)

        for agent_idx in range(rover_mngr.get_rovers_num()):
            pos = self.corner_particle_pos[:,agent_idx,:].squeeze(0).squeeze(0)
            # if envs_idx != None and len(envs_idx) == 1:
            #     pos = self.corner_particle_pos[:,agent_idx,:].unsqueeze(0)
            self.cloth_entity.set_particles_pos(pos,particles_idx_local=self.closest_particle_idx[agent_idx], envs_idx=envs_idx)
        self.set_particles_zero_velocity(envs_idx=envs_idx)

    def update_motion(self, rover_mngr, envs_idx=None):

        self.set_particles_zero_velocity(envs_idx=envs_idx)
        

        # self.set_particles_zero_velocity(envs_idx=envs_idx)
        # self.release_cloth_particles(rover_mngr=rover_mngr, envs_idx=envs_idx)
        # self.move_particles(rover_mngr=rover_mngr, envs_idx=envs_idx)
        # self.get_cloth_closest_particle_to_robot_sphere(rover_mngr=rover_mngr)
        # self.fix_cloth_particles(rover_mngr=rover_mngr,envs_idx=envs_idx)

    def reset_cloth_position(self, rover_mngr, envs_idx=None):
        
        # poss = rover_mngr.get_rovers_init_pos()
        # poss[:,:,2] = rover_mngr.get_rovers_sphere_pos(to_tensor=True, env_idx=envs_idx)[:,:,2]

        self.cloth_entity.set_position(self.info.position)

        # for agent_idx in range(rover_mngr.get_rovers_num()):
        #     pos = poss[:,agent_idx,:].squeeze(0).squeeze(0)
        #     # if envs_idx != None and len(envs_idx) == 1:
        #     #     pos = self.corner_particle_pos[:,agent_idx,:].unsqueeze(0)
        #     self.cloth_entity.set_particles_pos(pos,particles_idx_local=self.closest_particle_idx[agent_idx], envs_idx=envs_idx)
        self.set_particles_zero_velocity(envs_idx=envs_idx)