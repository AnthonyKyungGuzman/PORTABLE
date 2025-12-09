import genesis as gs
from env.env import ClothTransportEnv
from utils import TRAINING_STR, MovingAverageReward

from tqdm import tqdm
import torch
from PI_PH_MARL.SAC import SAC
import numpy as np
from PI_PH_MARL.PIMARL import check_nan

import time 



MEAN_CUM_REWS = []
STD_CUM_REWS  = []

def train(env_cfg, rl_cfg, logger):

    logger.info(f"{TRAINING_STR} : Creating training env ... ")
    train_env = ClothTransportEnv(env_cfg=env_cfg,
                                  rl_cfg=rl_cfg,
                                logger=logger,
                            show_viewer=env_cfg['sim']['show_viewer'])
    logger.info(f"{TRAINING_STR} : Training env created \U00002705 ")
    logger.info(f"{TRAINING_STR} : Training env info {train_env.get_env_info()}")

    # rewards_train_mavg = MovingAverageReward(window_size=100, num_envs=1, device=gs.device)
    # neighbor_reward_mavg = MovingAverageReward(window_size=100, num_envs=1, device=gs.device)
    # obstacle_reward_mavg = MovingAverageReward(window_size=100, num_envs=1, device=gs.device)
    # target_reward_mavg = MovingAverageReward(window_size=100, num_envs=1, device=gs.device)
    rewards_train_mavg = MovingAverageReward(window_size=100, device=gs.device)
    neighbor_reward_mavg = MovingAverageReward(window_size=100, device=gs.device)
    obstacle_reward_mavg = MovingAverageReward(window_size=100, device=gs.device)
    target_reward_mavg = MovingAverageReward(window_size=100, device=gs.device)

    
    logger.info(f"{TRAINING_STR} : Creating eval env ... ")
    eval_env = ClothTransportEnv(env_cfg=env_cfg.copy(),
                                rl_cfg=rl_cfg,
                                logger=logger,
                                show_viewer=False,
                                eval_mode=True)
    logger.info(f"{TRAINING_STR} : Eval env created \U00002705 ")
    logger.info(f"{TRAINING_STR} : Eval env info {eval_env.get_env_info()}")

    # rewards_eval_mavg = MovingAverageReward(window_size=100, num_envs=rl_cfg['rl']['n_env_eval'], device=gs.device)
    # neighbor_eval_reward_mavg = MovingAverageReward(window_size=100, num_envs=rl_cfg['rl']['n_env_eval'], device=gs.device)
    # obstacle_eval_reward_mavg = MovingAverageReward(window_size=100, num_envs=rl_cfg['rl']['n_env_eval'], device=gs.device)
    # target_eval_reward_mavg = MovingAverageReward(window_size=100, num_envs=rl_cfg['rl']['n_env_eval'], device=gs.device)

    rewards_eval_mavg = MovingAverageReward(window_size=100, device=gs.device)
    neighbor_eval_reward_mavg = MovingAverageReward(window_size=100,  device=gs.device)
    obstacle_eval_reward_mavg = MovingAverageReward(window_size=100,  device=gs.device)
    target_eval_reward_mavg = MovingAverageReward(window_size=100, device=gs.device)

    eval_reward_mavg = [rewards_eval_mavg, neighbor_eval_reward_mavg, obstacle_eval_reward_mavg, target_eval_reward_mavg]

    agent = SAC(rl_cfg=rl_cfg, logger=logger)
    if not env_cfg["args"].continue_training:
        agent.save_model()   # Saves the whole NN model
      
    states , _= train_env.reset()
    train_env.start_recording()
    logger.info(f"Training \U0001F3CB : Started Training \U0001F525")

    if env_cfg["args"].wandb:
        import wandb
        wandb.watch(agent.actor_net,            idx=0,log='all', log_freq=100, log_graph=True)
        wandb.watch(agent.q_value_net_1,        idx=1,log='all', log_freq=100, log_graph=True)
        wandb.watch(agent.q_value_net_2,        idx=2,log='all', log_freq=100, log_graph=True)
        wandb.watch(agent.q_value_target_net_1, idx=3,log='all', log_freq=100, log_graph=True)
        wandb.watch(agent.q_value_target_net_2, idx=4,log='all', log_freq=100, log_graph=True)

    # start_time = time.perf_counter()
    
    # for i in tqdm(range(rl_cfg['rl']['total_frames'])):
    #     # agent.tick()
    #     with torch.no_grad():
    #         actions = agent.act(states)
        
        
    #     next_states, rewards, dones, extras  = train_env.step(actions)
    #     states = next_states

    
    # end_time = time.perf_counter()
    # duration = end_time - start_time
    
    # print(f"📌 [REPORTE]: Sim done in {duration:.4f} seconds.")

    # return


    for i in tqdm(range(rl_cfg['rl']['total_frames'])):
        agent.tick()
        with torch.no_grad():
            actions = agent.act(states)
        
        
        next_states, rewards, dones, extras  = train_env.step(actions)
        agent.update(states, actions, next_states, rewards, dones, extras)
        # check_nan(actions,"actions_train")
        # check_nan(states,"states_train")
        # check_nan(rewards,"rewards_train")
        # check_nan(dones,"dones_train")

        states = next_states

        if torch.any(dones):
            #logging
            rewards_train_mavg.add_reward(extras["episode"]["total_avg_return"])

            neighbor_reward_mavg.add_reward(extras["episode"]["total_avg_rew_neighbor"])
            target_reward_mavg.add_reward(extras["episode"]["total_avg_rew_target"])

        if agent.get_current_frame() % rl_cfg["rl"]["log_frames"] == 0 and agent.get_current_frame() >= rl_cfg["rl"]["init_random_frames"]:

            
            # obstacle_reward_mavg.add_reward()
            if env_cfg["args"].wandb:
                import wandb
                wandb.log({"return_ma": rewards_train_mavg.get_average(), 
                        "return_neighbor_ma": neighbor_reward_mavg.get_average(),
                        #    "reward_obstacle_all_envs_ma": obstacle_reward_mavg.get_global_average(),
                        "return_target_ma": target_reward_mavg.get_average(),
                        "return_avg": extras["episode"]["total_avg_return"],
                        "return_neigh_avg": extras["episode"]["total_avg_rew_neighbor"],
                        "return_target_avg": extras["episode"]["total_avg_rew_target"],
                        "frame": agent.get_current_frame(),
                            })
            logger.info(f"Training \U0001F3CB : Frame: {agent.get_current_frame()} - return: {extras["episode"]["total_avg_return"]}" )
            logger.info(f"Training \U0001F3CB : Frame: {agent.get_current_frame()} - return target: {extras["episode"]["total_avg_rew_target"]}" )
            logger.info(f"Training \U0001F3CB : Frame: {agent.get_current_frame()} - return neighbor: {extras["episode"]["total_avg_rew_neighbor"]}" )

            if agent.started_training:
                loss_policy, loss_q_value_1, loss_q_value_2, alpha = agent.get_losses()
                logger.info(f"Training \U0001F3CB : Frame: {agent.get_current_frame()} - Policy loss: {loss_policy.item()}" )
                logger.info(f"Training \U0001F3CB : Frame: {agent.get_current_frame()} - Q1 loss: {loss_q_value_1.item()}" )
                logger.info(f"Training \U0001F3CB : Frame: {agent.get_current_frame()} - Q2 loss: {loss_q_value_2.item()}" )
                logger.info(f"Training \U0001F3CB : Frame: {agent.get_current_frame()} - Alpha: {alpha.item()}" )
                if env_cfg["args"].wandb:
                    import wandb
                    if torch.isnan(loss_policy) or torch.isnan(loss_q_value_1) or torch.isnan(loss_q_value_2):
                        wandb.run.alert(title="NAN Detected",
                                        text=f"Nan in Loss Policy {loss_policy.item()} or Q1 Loss {loss_q_value_1.item()} or Q2 Loss {loss_q_value_2.item()} at frame {agent.get_current_frame()}",
                                        level=wandb.AlertLevel.ERROR
                                        )
                        logger.error(f"NaN detected in policy loss  or q1 loss or q2 loss at frame {agent.get_current_frame()}")
                    wandb.log({"policy_loss": loss_policy.item(),
                            "q1_loss": loss_q_value_1.item(),
                            "q2_loss": loss_q_value_2.item(),
                            "alpha": alpha.item()})
            
            # logger.info(f"Training \U0001F3CB : Frame: {agent.get_current_frame()} - rewards: {torch.sum(torch.sum(rewards,dim=-1),dim=-1)}" )
            # logger.info(f"Training \U0001F3CB : Frame: {agent.get_current_frame()} - rewards envs avg: {torch.sum(torch.sum(rewards,dim=-1),dim=-1)/rl_cfg['rl']['n_env']}" )
            # if env_cfg["args"].wandb:
            #     import wandb
            #     wandb.log({"reward_all_envs_ma": rewards_train_mavg.get_global_average(), 
            #                "reward_neighbor_all_envs_ma": neighbor_reward_mavg.get_global_average(),
            #                "reward_obstacle_all_envs_ma": obstacle_reward_mavg.get_global_average(),
            #                "reward_target_all_envs_ma": target_reward_mavg.get_global_average(),
            #                "reward_all_envs_avg": torch.sum(torch.sum(rewards,dim=-1),dim=-1)/rl_cfg['rl']['n_env'],
            #                "reward_all_envs_sum": torch.sum(torch.sum(rewards,dim=-1),dim=-1),
            #                "frame": agent.get_current_frame(),
            #                 })
                
            # if agent.get_current_frame() % rl_cfg['rl']['frames_per_batch'] == 0 and agent.get_current_frame() >= rl_cfg['rl']['init_random_frames'] and agent.started_training:
            #     loss_policy, loss_q_value_1, loss_q_value_2, alpha = agent.get_losses()
            #     logger.info(f"Training \U0001F3CB : Frame: {agent.get_current_frame()} - Policy loss: {loss_policy.item()}" )
            #     logger.info(f"Training \U0001F3CB : Frame: {agent.get_current_frame()} - Q1 loss: {loss_q_value_1.item()}" )
            #     logger.info(f"Training \U0001F3CB : Frame: {agent.get_current_frame()} - Q2 loss: {loss_q_value_2.item()}" )
            #     logger.info(f"Training \U0001F3CB : Frame: {agent.get_current_frame()} - Alpha: {alpha.item()}" )
            #     if env_cfg["args"].wandb:
            #         import wandb
            #         if torch.isnan(loss_policy) or torch.isnan(loss_q_value_1) or torch.isnan(loss_q_value_2):
            #             wandb.run.alert(title="NAN Detected",
            #                             text=f"Nan in Loss Policy {loss_policy.item()} or Q1 Loss {loss_q_value_1.item()} or Q2 Loss {loss_q_value_2.item()} at frame {agent.get_current_frame()}",
            #                             level=wandb.AlertLevel.ERROR
            #                             )
            #             logger.error(f"NaN detected in policy loss  or q1 loss or q2 loss at frame {agent.get_current_frame()}")
            #         wandb.log({"policy_loss": loss_policy.item(),
            #                 "q1_loss": loss_q_value_1.item(),
            #                 "q2_loss": loss_q_value_2.item(),
            #                 "alpha": alpha.item()})


        if agent.get_current_frame() % rl_cfg["rl"]["save_trainer_interval"] == 0 and agent.get_current_frame() >= rl_cfg["rl"]["init_random_frames"]:
            agent.save() # Saves only the weights           
           
                # reward_envs = torch.sum(rewards,dim=-1)
                # reward_envs_neighbor = torch.sum(reward_neighbor,dim=-1)
                # reward_envs_target = torch.sum(reward_target,dim=-1)
                # reward_envs_obstacles = torch.sum(reward_obstacles,dim=-1)
                # # for env_idx in range(rl_cfg['rl']['n_env']):
                #     reward_str = "reward_"+str(env_idx)
                #     reward_ma_str = "reward_ma_"+str(env_idx)
                #     reward_std_str = "reward_std_"+str(env_idx)
                #     neighbor_reward_str = "neighbor_reward_"+str(env_idx)
                #     obstacle_reward_str = "obstacle_reward_"+str(env_idx)
                #     target_reward_str = "target_reward_"+str(env_idx)
                #     neighbor_reward_ma_str = "neighbor_reward_ma_"+str(env_idx)
                #     obstacle_reward_ma_str = "obstacle_reward_ma_"+str(env_idx)
                #     target_reward_ma_str = "target_reward_ma_"+str(env_idx)
                #     neighbor_reward_std_str = "neighbor_reward_std_"+str(env_idx)
                #     obstacle_reward_std_str = "obstacle_reward_std_"+str(env_idx)
                #     target_reward_std_str = "target_reward_std_"+str(env_idx)
                #     wandb.log({reward_str: reward_envs[env_idx], 
                #                reward_ma_str:  rewards_train_mavg.get_average()[env_idx], 
                #                reward_std_str: rewards_train_mavg.get_std_dev()[env_idx],
                #                neighbor_reward_str: reward_envs_neighbor[env_idx],
                #                obstacle_reward_str: reward_envs_obstacles[env_idx],
                #                target_reward_str: reward_envs_target[env_idx],
                #                neighbor_reward_ma_str: neighbor_reward_mavg.get_average()[env_idx],
                #                obstacle_reward_ma_str: obstacle_reward_mavg.get_average()[env_idx],
                #                target_reward_ma_str: target_reward_mavg.get_average()[env_idx],
                #                neighbor_reward_std_str: neighbor_reward_mavg.get_std_dev()[env_idx],
                #                obstacle_reward_std_str: obstacle_reward_mavg.get_std_dev()[env_idx],
                #                target_reward_std_str: target_reward_mavg.get_std_dev()[env_idx]})
                
                
        evaluate(rl_cfg, logger, agent, eval_env, eval_reward_mavg)
    
    agent.save()
    train_env.stop_recording()
    


def evaluate(rl_cfg, logger, agent, env, eval_reward_mavg):#(rl_cfg, agent, env, logger):

    rewards_eval_mavg, neighbor_eval_reward_mavg, obstacle_eval_reward_mavg, target_eval_reward_mavg = eval_reward_mavg

    # Evaluate if considered
    if agent.get_current_frame() % rl_cfg["rl"]["evaluation_interval"] == 0 and agent.get_current_frame() >= rl_cfg["rl"]["init_random_frames"]:
        

        cum_rew = np.zeros([rl_cfg["rl"]["num_test_episodes"]])
        with torch.no_grad():
            for episode in range(rl_cfg["rl"]["num_test_episodes"]):
                time_step = 0
                eval_dones = [False]
                eval_obs, _ = env.reset()
                eval_cum_rew = 0
                while not any(eval_dones) and time_step < rl_cfg["rl"]["max_frames_eval"]:
                    # eval_obs = torch.stack(eval_obs)
                    # if len(eval_obs.shape) == 3:
                    #     eval_obs = eval_obs.squeeze(1)
                    # eval_obs = eval_obs.unsqueeze(0)
                    eval_action_distribution = agent.act(eval_obs,action_distribution=True)
                    eval_actions = eval_action_distribution.mean
                    eval_obs, eval_rews, eval_dones, eval_info = env.step(eval_actions)
                    time_step += 1
                    eval_cum_rew += (rl_cfg["rl"]["reward_scaling"] * torch.sum(eval_rews,dim=-1)).item()
                    cum_rew[episode] = eval_cum_rew
                    # rewards_eval_mavg.add_reward(torch.tensor((eval_cum_rew,),device=gs.device,dtype=gs.tc_float))
                    # reward_neighbor, reward_target, reward_obstacles =env.get_rewards()
                    # neighbor_eval_reward_mavg.add_reward(torch.sum(reward_neighbor,dim=-1))
                    # obstacle_eval_reward_mavg.add_reward(torch.sum(reward_obstacles,dim=-1))
                    # target_eval_reward_mavg.add_reward(torch.sum(reward_target,dim=-1))

                logger.info(f"Time steps in eval episode {episode} : {time_step}")

                rewards_eval_mavg.add_reward(eval_info["episode"]["total_avg_return"])

                neighbor_eval_reward_mavg.add_reward(eval_info["episode"]["total_avg_rew_neighbor"])
                target_eval_reward_mavg.add_reward(eval_info["episode"]["total_avg_rew_target"])
                # obstacle_eval_reward_mavg.add_reward()

                env.trajectory_recorder.plot_trajectories(env_idx=0,
                                                figure_title=f"Tracer Trajectory Eval: {int(agent.get_current_frame()/rl_cfg['rl']['evaluation_interval'])} EP: {episode}",
                                                show_plot=False,
                                                file_name=f"{int(agent.get_current_frame()/rl_cfg['rl']['evaluation_interval'])}_ckpt_{episode}_ep")
    
                env.trajectory_recorder.save_environment_data(env_idx=0, filename=f"{int(agent.get_current_frame()/rl_cfg['rl']['evaluation_interval'])}_ckpt_{episode}_ep")
        
        mean_cum_rew = np.mean(cum_rew)
        std_cum_rew = np.std(cum_rew)
        if rl_cfg["args"].wandb:
            import wandb
            wandb.log({"eval_return_avg": mean_cum_rew, 
                    "eval_instance": int(agent.get_current_frame() / rl_cfg["rl"]["evaluation_interval"]),
                    "eval_return_ma": rewards_eval_mavg.get_average(),
                    # "eval_return_obstacle_ma": obstacle_eval_reward_mavg.get_average(),
                    "eval_return_neighbor_ma": neighbor_eval_reward_mavg.get_average(),
                    "eval_return_target_ma": target_eval_reward_mavg.get_average()
                    })
        logger.info("\n-------------------------------------------\n")
        logger.info(f"{TRAINING_STR}: Evaluation instance {int(agent.get_current_frame() / rl_cfg['rl']['evaluation_interval'])}")
        logger.info("")
        logger.info(f"{TRAINING_STR}: Cumulative Reward: mean is {mean_cum_rew} and std is {std_cum_rew}")
        logger.info("\n-------------------------------------------\n")
        MEAN_CUM_REWS.append(mean_cum_rew)
        STD_CUM_REWS.append(std_cum_rew)
        np.save(rl_cfg['rl']['eval_dir']+'/MEAN_CUM_REWS_'+rl_cfg['rl']['scenario_name']+'_'+str(agent.get_current_frame())+'_'+str(rl_cfg["rl"]["init_random_frames"])+'.npy', np.array(MEAN_CUM_REWS))
        np.save(rl_cfg['rl']['eval_dir']+'/STD_CUM_REWS_'+rl_cfg['rl']['scenario_name']+'_'+str(agent.get_current_frame())+'_'+str(rl_cfg["rl"]["init_random_frames"])+'.npy', np.array(STD_CUM_REWS)) 
        



 