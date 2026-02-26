from tqdm import tqdm
import torch
import math
import time

from lib.registry import EXPERIMENT_TRAIN_REGISTRY

from lib.constants import FIRE_STR, TRAINING_STR, SUCCESS_STR, FIRE_STR
from lib.core_utils import update_ma_tracker, get_ma_tracker_avg, get_sim_returns, plot_numpy_file


def eval_agent(agent, eval_func, eval_env, eval_ma_tracker, eval_clock, params, logger, wandb_session, mode_str = TRAINING_STR):
    agent.eval_mode()
    eval_func(agent, eval_env, eval_ma_tracker, eval_clock, params, logger, wandb_session, mode_str)
    agent.train_mode()

@EXPERIMENT_TRAIN_REGISTRY.register("Ctrl_PPOTrain")
def default_train_agent(agent,
                        train_clock,
                        train_env,
                        train_ma_tracker,
                        eval_clock, 
                        eval_env, 
                        eval_ma_tracker,
                        eval_func,
                        params,
                        logger,
                        wandb_session = None):
    
    # counter = 0
    # train_env.reset()
    # while True:
    #     finished = train_env.step_non_rl()
    #     if finished.any():
    #         counter +=1
    #     if counter > 100:
    #         break
   
    if wandb_session:
        for i, net in enumerate(agent.get_nets()):
            wandb_session.watch(net, idx=i, log='all', log_freq=100, log_graph=True)

    if params.rl_params.init_at_random_ep_len: #PPO specific parameter to initialize episode length randomly for each episode, which can help with exploration and prevent overfitting to a specific episode length.
            train_env.episode_length_buf = torch.randint_like(
                train_env.episode_length_buf, high=int(train_env.max_episode_length)
            )
        
    states = train_env.reset()
    train_env.start_recording()
    agent.train_mode()
    logger.info(f"{TRAINING_STR} : Started Training {FIRE_STR}")

    for i in tqdm(range(train_clock.get(unit='max_frame'))): #in this case max_frame is the total number of iterations
        train_clock.tick('t')
        
        start = time.time()
        # Rollout
        with torch.inference_mode():
            for _ in range(params.rl_params.max_steps_per_episode):
                # Sample actions
                actions = agent.act(states)
                # actions = torch.zeros_like(actions) #TODO remove, just for testing
                # actions[0,0] = 0 #TODO remove, just for testing
                # Step the environment
                next_states, rewards, dones, extras = train_env.step(actions)
                # Process the step
                agent.process_env_step(next_states, rewards, dones, extras)
                
                if torch.any(dones):
                    #logging
                    update_ma_tracker(params, train_ma_tracker, extras)
                
                states = next_states

            stop = time.time()
            collect_time = stop - start
            start = stop

            # Compute returns
            agent.compute_returns(states)
        
        train_env.curriculum_learning_update()

        # Update policy
        agent.update()

        stop = time.time()
        learn_time = stop - start
        

        # Log information
        if train_clock.get('frame') % params.rl_params.log_frames == 0:

            episode_ma_returns_dict = get_ma_tracker_avg(params, train_ma_tracker)
            episode_returns_dict = get_sim_returns(params, extras)
            if wandb_session:
                wandb_dict =  episode_ma_returns_dict | episode_returns_dict
                wandb_dict['frame'] = train_clock.get('frame')
                wandb_session.log(wandb_dict)

            logger.info(f"{TRAINING_STR}  instance: {int(train_clock.get('frame') / params.rl_params.frames_per_batch)}")
            for key, value in episode_returns_dict.items():
                logger.info(f"{TRAINING_STR} : Frame: {train_clock.get('frame')} - {key}: {value:.4f}")

            losses_dict = agent.get_losses() #get the tensor losses in a dictionary and the item inside 
            for key, value in losses_dict.items():
                logger.info(f"{TRAINING_STR} : Frame: {train_clock.get('frame')} - {key}: {value}")

            if wandb_session:
                if any(math.isnan(loss) for loss in losses_dict.values()):
                    nan_components = [
                                        f"{name}: {val.item()}" 
                                        for name, val in losses_dict.items() 
                                        ]
                    error_details = " or ".join(nan_components)
                    wandb_session.run.alert(title="NAN Detected",
                                    text=f"Nan in {error_details} at frame {train_clock.get('frame')}",
                                    level=wandb_session.AlertLevel.ERROR
                                    )
                    logger.error(f"NaN detected in {error_details} at frame {train_clock.get('frame')}")
                wandb_session.log(losses_dict)

            logger.info(f"{TRAINING_STR}  : Frame: {train_clock.get('frame')} - Collect Time: {collect_time:.2f} seconds - Learn Time: {learn_time:.2f} seconds")
            logger.info(f"{TRAINING_STR}  : Frame: {train_clock.get('frame')} - Learning Rate: {agent.learning_rate:.6f}")


        if train_clock.get('frame') % params.rl_params.save_trainer_interval == 0:
            agent.save() # Saves only the weights           
           
        if train_clock.get('frame') % params.rl_params.evaluation_interval == 0:
            eval_agent(agent, eval_func, eval_env, eval_ma_tracker, eval_clock, params, logger, wandb_session,TRAINING_STR)
            eval_env.curriculum_learning_update()
            
    
    agent.save()
    eval_agent(agent, eval_func, eval_env, eval_ma_tracker, eval_clock, params, logger, wandb_session,TRAINING_STR)
    train_env.stop_recording()
    logger.info(f"{TRAINING_STR}  : Frame: {train_clock.get('frame')} - Training Finished {SUCCESS_STR}" )

    directory = params.paths.training_metrics
    base_name = f"{params.rl_params.scenario_name}_rf_{params.rl_params.algorithm}"
    plot_numpy_file(directory, f"MEAN_CUM_REWS_{base_name}",
                            title=f"Mean Cumulative Rewards - {params.rl_params.scenario_name}")
    plot_numpy_file(directory, f"STD_CUM_REWS_{base_name}",
                        title=f"Std Cumulative Rewards - {params.rl_params.scenario_name}")

