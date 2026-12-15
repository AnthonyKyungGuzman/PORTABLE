# import genesis as gs
# 
# 
# from PI_PH_MARL.SAC import SAC
# from env.env import ClothTransportEnv
# 
# from utils import EVAL_STR, MovingAverageReward
import torch
import numpy as np
from tqdm import tqdm

from lib.core_utils import setup_session, get_clock
from lib.utils import get_experiment_func
from lib.constants import EVAL_STR

def eval(agent_class, env_class, params, logger, wandb_session=None):

    eval_env, eval_ma_tracker = setup_session(env_class, params, logger, EVAL_STR, 'eval')
    eval_func = get_experiment_func(params, logger, EVAL_STR, 'eval')

    eval_clock = get_clock(params, logger, 'eval')


    agent = agent_class(params, logger, eval_clock, 'eval')

    eval_func(agent, eval_env, eval_ma_tracker, eval_clock, params, logger, wandb_session, EVAL_STR)







