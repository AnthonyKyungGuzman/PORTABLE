from lib.core_utils import setup_session, get_clock
from lib.utils import get_experiment_func
from lib.constants import TRAINING_STR


def train(agent_class, env_class, params, logger, wandb_session=None):

    train_env, train_ma_tracker = setup_session(env_class, params, logger, TRAINING_STR, 'train')
    eval_env, eval_ma_tracker = setup_session(env_class, params, logger, TRAINING_STR, 'eval')

    train_func = get_experiment_func(params, logger, TRAINING_STR, 'train')
    eval_func = get_experiment_func(params, logger, TRAINING_STR, 'eval')

    train_clock = get_clock(params, logger, 'train')
    eval_clock = get_clock(params, logger, 'eval')

    agent = agent_class(params, logger, train_clock, 'train')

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
    

