from env.env import ClothTransportEnv
import genesis as gs
import pickle
from params import get_cfgs
from tqdm import tqdm

EVAL_STR = "Eval \U0001F575"


def eval(env_cfg, rl_cfg, logger):
    logger.info(f"{EVAL_STR} : Creating env ... ")
    env = ClothTransportEnv(env_cfg=env_cfg,
                            show_viewer=env_cfg['sim']['show_viewer'],
                            eval_mode=True)
    logger.info(f"{EVAL_STR} : Env created \U00002705 ")

    env.start_recording()
    
    for i in tqdm(range(350)):
        env.step()

    env.stop_recording()

