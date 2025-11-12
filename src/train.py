import pickle
import datetime
import shutil
import os
import genesis as gs
from env.env import ClothTransportEnv
from params import get_cfgs
from utils import setup_logger


def train(args):
    if args.pickle_file != "none":
        logFileName = "logs/" + args.pickle_file + f"/train_{datetime.datetime.now().strftime('%Y_%m_%d_%H%M%S')}.log"
        logger = setup_logger(args.exp_name, logFileName, max_bytes=500_000_000, backup_count=10)
        logger.info(f"Training \U0001F3CB : Loading pickle file - {args.pickle_file} ")
        env_cfg, train_cfg = pickle.load(open(f"logs/{args.pickle_file}/train_cfgs.pkl", "rb"))
        logger.info(f"Training \U0001F3CB : Loaded pickle file \U00002705 - {args.pickle_file} ")
    else:
        log_dir = f"logs/{args.exp_name}-{datetime.datetime.now().strftime('%Y_%m_%d_%H%M%S')}"
        if os.path.exists(log_dir):
            shutil.rmtree(log_dir)
        os.makedirs(log_dir, exist_ok=True)

        logFileName = log_dir + f"/train_{datetime.datetime.now().strftime('%Y_%m_%d_%H%M%S')}.log"
        logger = setup_logger(args.exp_name,logFileName, max_bytes=500_000_000, backup_count=10)
        logger.info(f"Training \U0001F3CB : Loading yaml param file - {args.params} ")

        env_cfg, train_cfg = get_cfgs(args)
        
        pickle.dump([env_cfg, train_cfg], open(f"{log_dir}/train_cfgs.pkl", "wb"),)
        env_cfg['sim']['log_dir'] = log_dir

        logger.info(f"Training \U0001F3CB : Loaded yaml param file \U00002705 - {args.params} ")

    logger.info(f"Training \U0001F3CB : Creating env ... ")
    env = ClothTransportEnv(env_cfg=env_cfg,
                            show_viewer=env_cfg['sim']['show_viewer'])
    logger.info(f"Training \U0001F3CB : Env created \U00002705 ")
    
    env.start_recording()
    
    for i in range(350):
        env.step()

    env.stop_recording()
    