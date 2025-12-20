import genesis as gs
from abc import ABC

from types import SimpleNamespace as SN

def gs_init(gs_config):
    gs.init(seed                = gs_config.seed,
            precision           = gs_config.precision,
            debug               = gs_config.debug,
            logging_level       = gs_config.logging_level,
            backend             = gs.gpu if gs_config.backend == "gpu" else gs.cpu,
            logger_verbose_time = gs_config.logger_verbose_time
            )
    
    return gs.device

def gs_display_settings(genesis_params_yaml, log_level, vis):
    '''
    Function that determines the logging level of the simulator and if the GUI will be displayed based
    on the params passed at the beginning of the run.
    
    :param genesis_params_yaml: Receives the yaml parameters to later be passed to the gs_init function
    :param log_level: logging level of simulator
    :param vis: Variable that determines if GUI will be showed or not
    '''

    genesis_params_yaml['genesis']['logging_level'] =  genesis_params_yaml['genesis']['logging_level']  if log_level == -1 else log_level
    genesis_params_yaml['genesis']['logging_level'] = 'INFO' if genesis_params_yaml['genesis']['logging_level'] == 'None' else genesis_params_yaml['genesis']['logging_level']
    genesis_params_yaml['genesis']['show_viewer'] =  genesis_params_yaml['genesis']['show_viewer']  if vis == -1 else vis

    return genesis_params_yaml
    


# def GS_Env(ABC):
#     def _init_():
#         return

#     @abstractmethod
#     def reset():
#         return
    
#     @abstractmethod
#     def step():
#         return