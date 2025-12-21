# import genesis as gs
# import torch
# import numpy as np
# from PI_PH_MARL.SAC import SAC
# from env.env import ClothTransportEnv
# from tqdm import tqdm
# from utils import EVAL_STR, MovingAverageReward

from lib.utils import setup_session
from lib.utils import EVAL_STR

def eval(agent, env_class, params, logger):
    eval_env, eval_ma_tracker = setup_session(env_class, params, logger, EVAL_STR, 'eval')


# def eval(agent, env_class, params, logger):

#     logger.info(f"{EVAL_STR} : Creating env ... ")
#     env = ClothTransportEnv(env_cfg=env_cfg,
#                             rl_cfg=rl_cfg,
#                             logger=logger,
#                             show_viewer=env_cfg['sim']['show_viewer'],
#                             eval_mode=True)
#     logger.info(f"{EVAL_STR} : Env created \U00002705 ")

#     agent = SAC(rl_cfg=rl_cfg, logger=logger, only_actor=True)
#     agent.load(rl_cfg['args'].checkpoint)
#     logger.info(f"{EVAL_STR} : Agent loaded from ckpt: {rl_cfg['args'].checkpoint} \U00002705 ")

#     agent.actor_net.device = gs.device
#     agent.actor_net.R_mean.device = gs.device
#     agent.actor_net.J_mean.device = gs.device
#     agent.actor_net.H_mean.device = gs.device
#     agent.actor_net.std_net.device = gs.device

#     env.start_recording()
    
#     rewards_eval_mavg = MovingAverageReward(window_size=100, device=gs.device)
#     cum_rew = np.zeros([rl_cfg["rl"]["num_test_episodes"]])
    
#     with torch.no_grad():
#         for episode in tqdm(range(rl_cfg["rl"]["num_test_episodes"])):
#             time_step = 0
#             eval_dones = [False]
#             eval_obs, _ = env.reset()
#             eval_cum_rew = 0
#             while not any(eval_dones) and time_step < rl_cfg["rl"]["max_frames_eval"]:
#                 eval_action_distribution = agent.act(eval_obs, action_distribution=True)
#                 eval_actions = eval_action_distribution.mean
#                 # eval_actions = torch.zeros_like(eval_actions)
#                 # eval_actions[0,0,0] = 0.3
#                 eval_obs, eval_rews, eval_dones, eval_info = env.step(eval_actions)
#                 time_step += 1
#                 eval_cum_rew += (rl_cfg["rl"]["reward_scaling"] * torch.sum(eval_rews,dim=-1)).item()
#                 cum_rew[episode] = eval_cum_rew
#                 rewards_eval_mavg.add_reward(torch.tensor((eval_cum_rew,),device=gs.device,dtype=gs.tc_float))

#             print(f"Time steps in episode {episode} : {time_step}")

#             env.trajectory_recorder.plot_trajectories(env_idx=0,
#                                             figure_title=f"Tracer Trajectory Eval: EP: {episode}",
#                                             show_plot=False,
#                                             file_name=f"ep_{episode}")

#             env.trajectory_recorder.save_environment_data(env_idx=0, filename=f"ep_{episode}")

#     mean_cum_rew = np.mean(cum_rew)
#     std_cum_rew = np.std(cum_rew)
#     logger.info(f"{EVAL_STR}: Cumulative Reward: mean is {mean_cum_rew} and std is {std_cum_rew}")

#     env.stop_recording()
