from lib.core_utils import setup_session, get_clock
from lib.utils import get_experiment_func
from lib.constants import TRAINING_STR


def train(agent_class, env_class, params, logger, wandb_session=None):

    train_env, train_ma_tracker = setup_session(env_class, params, logger, TRAINING_STR, 'train')
    train_func = get_experiment_func(params, logger, TRAINING_STR, 'train')
    train_clock = get_clock(params, logger, 'train')

    eval_env, eval_ma_tracker, eval_func, eval_clock = None, None, None, None

    if not params.genesis_params.test_sim:
        eval_env, eval_ma_tracker = setup_session(env_class, params, logger, TRAINING_STR, 'eval')
        eval_func = get_experiment_func(params, logger, TRAINING_STR, 'eval')
        eval_clock = get_clock(params, logger, 'eval')  

    n_agents = params.genesis_params.env.n_agents - 1 if params.genesis_params.env.n_agents > 1 else 1 
    n_agents = params.genesis_params.env.n_agents if params.rl_params.algorithm == "MAPPO" else n_agents

    agent = agent_class(params, logger, train_clock, 'train', n_agents )

    train_func(agent,
               train_clock,
               train_env,
               train_ma_tracker,
               eval_clock,
               eval_env,
               eval_ma_tracker,
               eval_func,
               params,
               logger,
               wandb_session
               )
    

