import pickle
import genesis as gs
from env.env import ClothTransportEnv
from params import get_cfgs

from tqdm import tqdm



def train(args, logger):
    if args.pickle_file != "none":
        logger.info(f"Training \U0001F3CB : Loading pickle file - {args.pickle_file} ")
        env_cfg, train_cfg = pickle.load(open(f"logs/{args.pickle_file}/train_cfgs.pkl", "rb"))
        logger.info( f"Training \U0001F3CB : Loaded pickle file \U00002705 - {args.pickle_file} ")
    else:
        logger.info(f"Training \U0001F3CB : Loading yaml param file - {args.params} ")
        env_cfg, train_cfg = get_cfgs(args)
        pickle.dump([env_cfg, train_cfg], open(f"{args.log_dir}/train_cfgs.pkl", "wb"),)
        env_cfg['sim']['log_dir'] = args.log_dir
        logger.info(f"Training \U0001F3CB : Loaded yaml param file \U00002705 - {args.params} ")
    
    logger.info(f"Training \U0001F3CB : Env params - {env_cfg} ")
    logger.info(f"Training \U0001F3CB : Train params - {train_cfg}")

    logger.info(f"Training \U0001F3CB : Creating env ... ")
    env = ClothTransportEnv(env_cfg=env_cfg,
                            logger=logger,
                            show_viewer=env_cfg['sim']['show_viewer'])
    logger.info(f"Training \U0001F3CB : Env created \U00002705 ")
    # logger.info(f"Training \U0001F3CB : Env entities info {env.get_env_entities_info()}")
   
    env.start_recording()
    # logger.info(f"Training \U0001F3CB : Started Training \U0001F525")

    for i in tqdm(range(500)):
        env.step()

    env.stop_recording()
    





 