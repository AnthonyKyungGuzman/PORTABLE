from env.env import ClothTransportEnv
import genesis as gs
import pickle
import os
import datetime
from params import get_cfgs
from utils import setup_logger


def eval(args):
    if args.pickle_file != "none":
        logFileName = "logs/" + args.pickle_file + f"/eval_{datetime.datetime.now().strftime('%Y_%m_%d_%H%M%S')}.log"
        logger = setup_logger(args.exp_name, logFileName, max_bytes=500_000_000, backup_count=10)
        logger.info(f"Eval \U0001F575 : Loading pickle file - {args.pickle_file} ")
        env_cfg, rl_cfg = pickle.load(open(f"logs/{args.pickle_file}/eval_cfgs.pkl", "rb"))
        logger.info(f"Eval \U0001F575 : Loaded pickle file \U00002705 - {args.pickle_file} ")
    else:
        log_dirs = [os.path.join("logs", d) for d in os.listdir("logs") if os.path.isdir(os.path.join("logs", d))]
        latest_log_dir = max(log_dirs, key=os.path.getmtime)
        logFileName = latest_log_dir + f"/eval_{datetime.datetime.now().strftime('%Y_%m_%d_%H%M%S')}.log"
        logger = setup_logger(args.exp_name,logFileName, max_bytes=500_000_000, backup_count=10)
        logger.info(f"Eval \U0001F575 : Loading yaml param file - {args.params} ")
        env_cfg, rl_cfg = get_cfgs(args)
        pickle.dump([env_cfg, rl_cfg], open(f"{latest_log_dir}/eval_cfgs.pkl", "wb"),)
        logger.info(f"Eval \U0001F575 : Loaded yaml param file \U00002705 - {args.params} ")

    logger.info(f"Eval \U0001F575 : Creating env ... ")
    env = ClothTransportEnv(env_cfg=env_cfg,
                            show_viewer=env_cfg['sim']['show_viewer'])
    logger.info(f"Eval \U0001F575 : Env created \U00002705 ")

    env.start_recording()
    
    for i in range(350):
        env.step()

    env.stop_recording()