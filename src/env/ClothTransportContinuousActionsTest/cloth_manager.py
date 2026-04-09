
import torch
import genesis as gs
from types import SimpleNamespace as SN

#TODO: fix visualization of cloth (fix particles works good, but when we move the particles to follow the robot sphere it does not work as expected))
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
            self.cloth_entity = scene.add_entity(   material=gs.materials.PBD.Cloth(),
                                                        # material=gs.materials.PBD.Cloth(rho=self.info.rho,
                                                        #                         #   static_friction=0.08,
                                                        #                         #  kinetic_friction=0.1,
                                                        #                          stretch_compliance=0.1,
                                                        #                         #  bending_compliance=0.01,
                                                        #                         #  stretch_relaxation= 1,
                                                        #                          bending_relaxation=0.1,
                                                        #                          air_resistance=0), #,bending_compliance=5,,stretch_relaxation= 0.1,stretch_compliance=0.1  


                                                    # rho=self.info.rho,
                                                                                    
                                                    #                                 static_friction=0,

                                                    #                                 kinetic_friction=0,

                                                    #                                 stretch_compliance=0,

                                                    #                                 bending_compliance=0.0,

                                                    #                                 stretch_relaxation=0.5,

                                                    #                                 bending_relaxation=0.3,

                                                    #                                 air_resistance=0

                                                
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

            
    def fix_cloth_to_rovers(self, rover_mngr): #genesis sim not working as it should
        for agent_idx in range(rover_mngr.get_rovers_num()):
            sphere_link_id = rover_mngr.rovers[agent_idx].agent.get_link('sphere_sheet_holder_link')
            self.cloth_entity.fix_particles_to_link(sphere_link_id.idx_local, particles_idx_local=self.closest_particle_idx[agent_idx])
        
    def get_cloth_closest_particle_to_robot_sphere(self, rover_mngr):
        rovers_pos = rover_mngr.get_rovers_sphere_pos()
        self.corner_particle_pos = rovers_pos
        self.prev_corner_particle_pos = rovers_pos
        for agent_idx in range(rover_mngr.get_rovers_num()):
            self.closest_particle_idx.append(self.cloth_entity.find_closest_particle(rovers_pos[agent_idx]).unsqueeze(1))

    def fix_cloth_particles(self,rover_mngr, envs_idx=None): #DEBUG
        for agent_idx in range(rover_mngr.get_rovers_num()):
            self.cloth_entity.fix_particles(particles_idx_local=self.closest_particle_idx[agent_idx], envs_idx=envs_idx)

    def release_cloth_particles(self,rover_mngr, envs_idx=None): #DEBUG
        for agent_idx in range(rover_mngr.get_rovers_num()):
            self.cloth_entity.release_particle(particles_idx_local=self.closest_particle_idx[agent_idx], envs_idx=envs_idx)

    def move_particles(self, rover_mngr, envs_idx=None):
        self.corner_particle_pos = rover_mngr.get_rovers_sphere_pos(to_tensor=True, env_idx=envs_idx)

        # if envs_idx != None:
        #     self.info['corner_particle_pos'] = self.info['corner_particle_pos'][envs_idx] 
        
        for agent_idx in range(rover_mngr.get_rovers_num()):
            pos = self.corner_particle_pos[:,agent_idx,:]
            if envs_idx != None and len(envs_idx) == 1:
                pos = self.corner_particle_pos[:,agent_idx,:].unsqueeze(0)
            self.cloth_entity.set_particles_pos(pos,particles_idx_local=self.closest_particle_idx[agent_idx], envs_idx=envs_idx)

        # if init:
        #     max_vel = 1    
        #     particles_vel = self.cloth_entity.get_particles_vel()
        #     particles_vel_clamped = torch.clamp(particles_vel, min=-max_vel, max=max_vel)
        #     self.cloth_entity.set_particles_vel(particles_vel_clamped)

    def update_motion(self, rover_mngr, envs_idx=None):
        self.release_cloth_particles(rover_mngr=rover_mngr, envs_idx=envs_idx)
        self.move_particles(rover_mngr=rover_mngr, envs_idx=envs_idx)
        self.fix_cloth_particles(rover_mngr=rover_mngr,envs_idx=envs_idx)