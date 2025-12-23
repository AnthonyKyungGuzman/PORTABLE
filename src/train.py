from lib.utils import setup_session, get_experiment_func
from lib.constants import TRAINING_STR


def train(agent, env_class, clock, params, logger, wandb_session=None):

    train_env, train_ma_tracker = setup_session(env_class, params, logger, TRAINING_STR, 'train')
    eval_env, eval_ma_tracker = setup_session(env_class, params, logger, TRAINING_STR, 'eval')

    train_func = get_experiment_func(params, logger, TRAINING_STR, 'train')
    eval_func = get_experiment_func(params, logger, TRAINING_STR, 'eval')

    train_func(agent,
               clock,
               train_env,
               train_ma_tracker,
               eval_env,
               eval_ma_tracker,
               eval_func,
               params,
               logger,
               wandb_session
               )
    

