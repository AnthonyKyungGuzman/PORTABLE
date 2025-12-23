import numpy as np
import torch
import tqdm


from lib.constants import EVAL_STR


def default_eval_agent(agent, eval_env, eval_ma_tracker, clock, params, logger, wandb_session = None, mode_str = EVAL_STR):

    print("test")

#     eval_env.start_recording()
#     cum_rew = np.zeros([rl_cfg["rl"]["num_test_episodes"]])
    
#     with torch.no_grad():
#         for episode in tqdm(range(params.rl_params.num_test_episodes)):
#             time_step = 0
#             eval_dones = [False]
#             eval_obs, _ = eval_env.reset()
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

#     eval_env.stop_recording()






# MEAN_CUM_REWS = []
# STD_CUM_REWS  = []
# def evaluate(rl_cfg, logger, agent, env, eval_reward_mavg):#(rl_cfg, agent, env, logger):

#     rewards_eval_mavg, neighbor_eval_reward_mavg, obstacle_eval_reward_mavg, target_eval_reward_mavg = eval_reward_mavg

#     # Evaluate if considered
#     if agent.get_current_frame() % rl_cfg["rl"]["evaluation_interval"] == 0 and agent.get_current_frame() >= rl_cfg["rl"]["init_random_frames"]:
        
#         logger.info(f"{TRAINING_STR}:  Starting Evaluation")

#         cum_rew = np.zeros([rl_cfg["rl"]["num_test_episodes"]])
#         with torch.no_grad():
#             for episode in range(rl_cfg["rl"]["num_test_episodes"]):
#                 time_step = 0
#                 eval_dones = [False]
#                 eval_obs, _ = env.reset()
#                 eval_cum_rew = 0
#                 while not any(eval_dones) and time_step < rl_cfg["rl"]["max_frames_eval"]:
#                     # eval_obs = torch.stack(eval_obs)
#                     # if len(eval_obs.shape) == 3:
#                     #     eval_obs = eval_obs.squeeze(1)
#                     # eval_obs = eval_obs.unsqueeze(0)
#                     eval_action_distribution = agent.act(eval_obs,action_distribution=True)
#                     eval_actions = eval_action_distribution.mean
#                     eval_obs, eval_rews, eval_dones, eval_info = env.step(eval_actions)
#                     time_step += 1
#                     eval_cum_rew += (rl_cfg["rl"]["reward_scaling"] * torch.sum(eval_rews,dim=-1)).item()
#                     cum_rew[episode] = eval_cum_rew
#                     # rewards_eval_mavg.add_reward(torch.tensor((eval_cum_rew,),device=gs.device,dtype=gs.tc_float))
#                     # reward_neighbor, reward_target, reward_obstacles =env.get_rewards()
#                     # neighbor_eval_reward_mavg.add_reward(torch.sum(reward_neighbor,dim=-1))
#                     # obstacle_eval_reward_mavg.add_reward(torch.sum(reward_obstacles,dim=-1))
#                     # target_eval_reward_mavg.add_reward(torch.sum(reward_target,dim=-1))

#                 logger.info(f"Time steps in eval episode {episode} : {time_step}. - Return: {eval_info["episode"]["total_avg_return"]}")

#                 rewards_eval_mavg.add_reward(eval_info["episode"]["total_avg_return"])

#                 neighbor_eval_reward_mavg.add_reward(eval_info["episode"]["total_avg_rew_neighbor"])
#                 target_eval_reward_mavg.add_reward(eval_info["episode"]["total_avg_rew_target"])
#                 # obstacle_eval_reward_mavg.add_reward()

#                 env.trajectory_recorder.plot_trajectories(env_idx=0,
#                                                 figure_title=f"Tracer Trajectory Eval: {int(agent.get_current_frame()/rl_cfg['rl']['evaluation_interval'])} EP: {episode}",
#                                                 show_plot=False,
#                                                 file_name=f"{int(agent.get_current_frame()/rl_cfg['rl']['evaluation_interval'])}_ckpt_{episode}_ep")
    
#                 env.trajectory_recorder.save_environment_data(env_idx=0, filename=f"{int(agent.get_current_frame()/rl_cfg['rl']['evaluation_interval'])}_ckpt_{episode}_ep")
        
#         mean_cum_rew = np.mean(cum_rew)
#         std_cum_rew = np.std(cum_rew)
#         if rl_cfg["args"].wandb:
#             import wandb
#             wandb.log({"eval_return_avg": mean_cum_rew, 
#                     "eval_instance": int(agent.get_current_frame() / rl_cfg["rl"]["evaluation_interval"]),
#                     "eval_return_ma": rewards_eval_mavg.get_average(),
#                     # "eval_return_obstacle_ma": obstacle_eval_reward_mavg.get_average(),
#                     "eval_return_neighbor_ma": neighbor_eval_reward_mavg.get_average(),
#                     "eval_return_target_ma": target_eval_reward_mavg.get_average()
#                     })
#         logger.info("\n-------------------------------------------\n")
#         logger.info(f"{TRAINING_STR}: Evaluation instance {int(agent.get_current_frame() / rl_cfg['rl']['evaluation_interval'])}")
#         logger.info("")
#         logger.info(f"{TRAINING_STR}: Cumulative Reward: mean is {mean_cum_rew} and std is {std_cum_rew}")
#         logger.info("\n-------------------------------------------\n")
#         MEAN_CUM_REWS.append(mean_cum_rew)
#         STD_CUM_REWS.append(std_cum_rew)
#         np.save(rl_cfg['rl']['eval_dir']+'/MEAN_CUM_REWS_'+rl_cfg['rl']['scenario_name']+'_'+str(agent.get_current_frame())+'_'+str(rl_cfg["rl"]["init_random_frames"])+'.npy', np.array(MEAN_CUM_REWS))
#         np.save(rl_cfg['rl']['eval_dir']+'/STD_CUM_REWS_'+rl_cfg['rl']['scenario_name']+'_'+str(agent.get_current_frame())+'_'+str(rl_cfg["rl"]["init_random_frames"])+'.npy', np.array(STD_CUM_REWS)) 
        



 