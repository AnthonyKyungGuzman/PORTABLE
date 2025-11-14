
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
        self.info['rho'] = 0.5 #float(entities_cfg['cloth']['rho'] * torch.rand(entities_cfg['cloth']['n_cloths']))
        self.info['scaled_dim'] = self.info['dim']*torch.tensor(self.info['scale'])
        self.info['position'] = (position[0], position[1], self.z_starting_value ) #TODO: change to be random position in x and y
        
        if display:
            self.cloth_entity = scene.add_entity(material=gs.materials.PBD.Cloth(rho=self.info['rho'], stretch_compliance=0.1,bending_compliance=5, stretch_relaxation= 1),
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
            
    def fix_cloth_to_rovers(self, tracer_mngr):
        # self.info[]

        for agent in range(tracer_mngr.info["num_tracers"]):
            sphere_link_id = tracer_mngr.tracers[agent].agent.get_link('sphere_sheet_holder_link')
            pos=tracer_mngr.tracers[agent].agent.get_links_pos(links_idx_local=sphere_link_id.idx_local)
            closest_particle_idx = self.cloth_entity.find_closest_particle(pos.cpu().squeeze().squeeze().tolist())
            self.cloth_entity.fix_particles_to_link(sphere_link_id.idx_local, particles_idx_local=closest_particle_idx)

#         pos=self.tracers[agent].get_links_pos(links_idx_local=sphere_link_id.idx_local)
#         self.cloth_info['closest_particle_idx'].append(self.cloth_entity.find_closest_particle(pos.cpu().squeeze().squeeze().tolist()))
        
    def get_cloth_closest_particle_to_robot_sphere(self,tracer_mngr):
        self.info['closest_particle_idx'] = []
        for agent in range(tracer_mngr.info["num_tracers"]):
            sphere_link_id = tracer_mngr.tracers[agent].agent.get_link('sphere_sheet_holder_link')
            pos=tracer_mngr.tracers[agent].agent.get_links_pos(links_idx_local=sphere_link_id.idx_local)
            self.info['closest_particle_idx'].append(self.cloth_entity.find_closest_particle(pos.cpu().squeeze().squeeze().tolist()))

    def update_position(self,agent, agent_idx):
        sphere_link_id = agent.get_link('sphere_sheet_holder_link')
        pos=agent.get_links_pos(links_idx_local=sphere_link_id.idx_local)
        self.cloth_entity.set_particles_pos(torch.tensor(pos.cpu().squeeze().numpy(), device=gs.device, dtype=gs.tc_float),particles_idx_local=self.info['closest_particle_idx'][agent_idx])
