import genesis as gs
from abc import ABC


def gs_init(gs_config):
    gs.init(seed                = gs_config.seed,
            precision           = gs_config.precision,
            debug               = gs_config.debug,
            logging_level       = gs_config.logging_level,
            backend             = gs.gpu if gs_config.backend == "gpu" else gs.cpu,
            logger_verbose_time = gs_config.logger_verbose_time
            )
    
def gs_params_parse():
    pass
    


def GS_Env(ABC):
    def _init_():
        return

    @abstractmethod
    def reset():
        return
    
    @abstractmethod
    def step():
        return