from tqdm import tqdm
import torch

from lib.utils import FIRE_STR, TRAINING_STR, SUCCESS_STR, FIRE_STR


def default_train_agent(agent,
                        clock,
                        train_env,
                        train_ma_tracker, 
                        eval_env, 
                        eval_ma_tracker,
                        eval_func,
                        params,
                        logger,
                        wandb_session = None):


   
    if not env_cfg["args"].continue_training:
        agent.save_model()   # Saves the whole NN model
      
    

    if wandb_session:
        for i, net in enumerate(agent.get_nets()):
            wandb_session.watch(net, idx=i, log='all', log_freq=100, log_graph=True)
        
    states , _= train_env.reset()
    train_env.start_recording()
    logger.info(f"{TRAINING_STR} : Started Training {FIRE_STR}")

    for i in tqdm(range(rl_cfg['rl']['total_frames'])):
        agent.tick()
        with torch.no_grad():
            actions = agent.act(states)
        
        next_states, rewards, dones, extras  = train_env.step(actions)
        agent.update(states, actions, next_states, rewards, dones, extras)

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
            logger.info(f"{TRAINING_STR}  instance: {int(agent.get_current_frame() / rl_cfg["rl"]['frames_per_batch'])}")

            logger.info(f"{TRAINING_STR} : Frame: {agent.get_current_frame()} - return: {extras["episode"]["total_avg_return"]}" )
            logger.info(f"{TRAINING_STR}  : Frame: {agent.get_current_frame()} - return target: {extras["episode"]["total_avg_rew_target"]}" )
            logger.info(f"{TRAINING_STR}  : Frame: {agent.get_current_frame()} - return neighbor: {extras["episode"]["total_avg_rew_neighbor"]}" )

            if agent.started_training:
                loss_policy, loss_q_value_1, loss_q_value_2, alpha = agent.get_losses()
                logger.info(f"{TRAINING_STR}  : Frame: {agent.get_current_frame()} - Policy loss: {loss_policy.item()}" )
                logger.info(f"{TRAINING_STR}  : Frame: {agent.get_current_frame()} - Q1 loss: {loss_q_value_1.item()}" )
                logger.info(f"{TRAINING_STR}  : Frame: {agent.get_current_frame()} - Q2 loss: {loss_q_value_2.item()}" )
                logger.info(f"{TRAINING_STR}  : Frame: {agent.get_current_frame()} - Alpha: {alpha.item()}" )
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
        


        if agent.get_current_frame() % rl_cfg["rl"]["save_trainer_interval"] == 0 and agent.get_current_frame() >= rl_cfg["rl"]["init_random_frames"]:
            agent.save() # Saves only the weights           
           
                
        evaluate(rl_cfg, logger, agent, eval_env, eval_reward_mavg)
    
    agent.save()
    train_env.stop_recording()
    

