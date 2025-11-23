import genesis as gs
from env.env import ClothTransportEnv
from utils import TRAINING_STR

from tqdm import tqdm
import torch


def train(env_cfg, rl_cfg, logger):

    logger.info(f"{TRAINING_STR} : Creating training env ... ")
    train_env = ClothTransportEnv(env_cfg=env_cfg,
                                  rl_cfg=rl_cfg,
                                logger=logger,
                            show_viewer=env_cfg['sim']['show_viewer'])
    logger.info(f"{TRAINING_STR} : Training env created \U00002705 ")
    logger.info(f"{TRAINING_STR} : Training env info {train_env.get_env_info()}")


    # logger.info(f"{TRAINING_STR} : Creating eval env ... ")
    # eval_env = ClothTransportEnv(env_cfg=env_cfg,
    #                             rl_cfg=rl_cfg,
    #                             logger=logger,
    #                             show_viewer=env_cfg['sim']['show_viewer'],
    #                             eval_mode=True)
    # logger.info(f"{TRAINING_STR} : Eval env created \U00002705 ")
    # logger.info(f"{TRAINING_STR} : Eval env info {eval_env.get_env_info()}")

    
   
    states , _= train_env.reset()
    train_env.start_recording()
    # logger.info(f"Training \U0001F3CB : Started Training \U0001F525")
    action = torch.zeros((rl_cfg['rl']['n_env'], train_env.tracer_mngr.info["num_tracers"], 2 ),device=gs.device, dtype=gs.tc_float)
    action[:,:,0] = -50
    action[:,:,1] = 50
    for i in tqdm(range(300)):
        next_states, rewards, dones, extras  = train_env.step(action)

    train_env.get_return()
    train_env.get_extras()
    train_env.get_rewards() #getting each component of the reward for debug purposes
    # eval = 1
    # for i in range(env_cfg['rl']['n_env']):
    #     env.trajectory_recorder.plot_trajectories(env_idx=i,
    #                                             figure_title=f"Tracer Trajectory Eval: {eval}",
    #                                             show_plot=False,
    #                                             file_name=f"ckpt_{eval}")
    #     env.trajectory_recorder.save_environment_data(env_idx=i,filename=f"ckpt_{eval}")
    #     env.trajectory_recorder.clear_environment_data(env_idx=0)
        
        
    # env.trajectory_recorder.save_data(filename=f"all_envs_ckpt_{eval}")
    train_env.stop_recording()
    





 