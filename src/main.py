from eval import eval
from train import train
from lib.utils import initialize_system, system_config
from lib.utils import get_agent, get_env_class, get_clock
from lib.constants import TRAINING_STR, EVAL_STR, PROJECT_NAME
from params import parse_args, params_config


def _wandb_init(params):
    import wandb
    num_envs = params.rl_params.n_env_eval if params.eval else params.rl_params.n_env
    group_str = EVAL_STR if params.eval else TRAINING_STR
    return wandb.init(project= PROJECT_NAME, 
                name=params.genesis_params.env_name,
                group=group_str[:-2],
                config={"num_envs":num_envs},
                dir=params.paths.root
                )


def main(args):
    #Function in charge of setting the logger, logging directory
    logger, paths = initialize_system(args)

    params = params_config(args, logger, paths)

    system_config(params, logger)
    
    wandb_session = None
    if params.use_wandb:
        wandb_session = _wandb_init(params)

    clock = get_clock(params, logger)
    agent = get_agent(params, logger)
    env_class = get_env_class(params, logger)

    if params.eval:
        eval(agent, env_class, clock, params, logger, wandb_session)
    else:
        train(agent, env_class, clock, params, logger, wandb_session)
        
    if wandb_session:
        wandb_session.finish()
   


if __name__ == "__main__":
    main(parse_args())
