
from lib.registry import AGENT_REGISTRY, ENVS_REGISTRY, EXPERIMENT_EVAL_REGISTRY, EXPERIMENT_TRAIN_REGISTRY



def get_agent_class(params, logger):

    agent_name = params.rl_params.algorithm
    
    if agent_name not in AGENT_REGISTRY.list_all:
        logger.error(f"Algorithm {agent_name} not found in registry")
        raise ValueError(f"Unknown agent: {agent_name}")
    
    logger.info(f"Getting agent: {agent_name}")

    # agent = AGENT_REGISTRY[agent_name](params, logger)

    # logger.info(f"Agent {agent_name} initialized successfully {SUCCESS_STR}")
    
    return AGENT_REGISTRY.get(agent_name)

def get_env_class(params, logger):

    env_name = params.genesis_params.env_name
    
    if env_name not in ENVS_REGISTRY.list_all:
        logger.error(f"Environment {env_name} not found in registry")
        raise ValueError(f"Unknown environment: {env_name}")
    
    logger.info(f"Getting {env_name}")

    return ENVS_REGISTRY.get(env_name)


def get_experiment_func(params, logger, mode_str, mode):

    func_name = params.rl_params.train_func
    registry = None
    match mode:
        case 'train':
            registry = EXPERIMENT_TRAIN_REGISTRY
        case 'eval' | _:     
            registry = EXPERIMENT_EVAL_REGISTRY
        
    if func_name not in registry.list_all:
        logger.error(f"{mode_str}: function {func_name} not found in registry in mode {mode}")
        raise ValueError(f"Unknown experiment function: {func_name} in mode {mode}")

    logger.info(f"{mode_str}: Getting experiment function {func_name} for mode {mode}")

    return registry.get(func_name)






