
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
        self.info['position'] = (position[0], position[1], self.z_starting_value ) #TODO: change to be random position in x and y
        
        if display:
            self.cloth_entity = scene.add_entity(material=gs.materials.PBD.Cloth(rho=self.info['rho']),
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