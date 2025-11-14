from env.tracer.tracer import Tracer

class TracerManager():
    def __init__(self,scene,  num_tracers=4, cloth_dim=(2.63,2.63) ):
        self.tracers = []
        self.info = {}
        # self.info["num_tracers"] = num_tracers if num_tracers >= 4 else 4
        self.info["num_tracers"] = num_tracers
        self.info["cloth_dim"] = cloth_dim 
        self._generate_tracers(scene)
    
    def _generate_tracers(self, scene):
        position = self._get_init_position()
        for i in range(self.info["num_tracers"]):
            self.tracers.append(Tracer(scene, position))


    def _get_init_position(self):
        return (-90,0)
    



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