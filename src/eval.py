from env.env import ClothTransportEnv
import genesis as gs
import pickle
import os
import datetime
from params import get_cfgs
from utils import setup_logger

from tqdm import tqdm


def eval(args, logger):
    if args.pickle_file != "none":
        logger.info(f"Eval \U0001F575 : Loading pickle file - {args.pickle_file} ")
        env_cfg, rl_cfg = pickle.load(open(f"logs/{args.pickle_file}/eval_cfgs.pkl", "rb"))
        logger.info(f"Eval \U0001F575 : Loaded pickle file \U00002705 - {args.pickle_file} ")
    else:
        logger.info(f"Eval \U0001F575 : Loading yaml param file - {args.params} ")
        env_cfg, rl_cfg = get_cfgs(args)
        pickle.dump([env_cfg, rl_cfg], open(f"{args.log_dir}/eval_cfgs.pkl", "wb"),)
        env_cfg['sim']['log_dir'] = args.log_dir
        logger.info(f"Eval \U0001F575 : Loaded yaml param file \U00002705 - {args.params} ")

    logger.info(f"Eval \U0001F575 : Creating env ... ")
    env = ClothTransportEnv(env_cfg=env_cfg,
                            show_viewer=env_cfg['sim']['show_viewer'])
    logger.info(f"Eval \U0001F575 : Env created \U00002705 ")

    env.start_recording()
    
    for i in tqdm(range(350)):
        env.step()

    env.stop_recording()

