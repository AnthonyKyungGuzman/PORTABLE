import genesis as gs
from env.env import ClothTransportEnv
from utils import TRAINING_STR

from tqdm import tqdm




def train(env_cfg, rl_cfg, logger):

    logger.info(f"{TRAINING_STR} : Creating env ... ")
    env = ClothTransportEnv(env_cfg=env_cfg,
                            logger=logger,
                            show_viewer=env_cfg['sim']['show_viewer'])
    logger.info(f"{TRAINING_STR} : Env created \U00002705 ")
    logger.info(f"{TRAINING_STR} : Env info {env.get_env_info()}")
   
    env.start_recording()
    # logger.info(f"Training \U0001F3CB : Started Training \U0001F525")

    for i in tqdm(range(100)):
        env.step()

    env.stop_recording()
    





 