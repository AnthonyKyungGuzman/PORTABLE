from tqdm import tqdm
import torch
import math

from lib.registry import EXPERIMENT_TRAIN_REGISTRY

from lib.constants import FIRE_STR, TRAINING_STR, SUCCESS_STR, FIRE_STR
from lib.core_utils import update_ma_tracker, get_ma_tracker_avg, get_sim_returns, plot_numpy_file

@EXPERIMENT_TRAIN_REGISTRY.register("DefaultTrain")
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
   
    if wandb_session:
        for i, net in enumerate(agent.get_nets()):
            wandb_session.watch(net, idx=i, log='all', log_freq=100, log_graph=True)
        
    states = train_env.reset()
    train_env.start_recording()
    logger.info(f"{TRAINING_STR} : Started Training {FIRE_STR}")

    for i in tqdm(range(train_clock.get(unit='max_frame'))):
        train_clock.tick('t')
       
        actions = agent.act(states)

        # actions = torch.zeros((params.rl_params.n_env,params.rl_params.n_actions),device=params.device)
        # if i < 15:
        #     actions[0,2] = 1.0
        # else: 
        #     actions[0,7] = 1.0
        # actions[0,2] = 1.0
        # actions[0,7] = 1.0

        

        next_states, rewards, dones, extras  = train_env.step(actions)
        agent.update(states, actions, next_states, rewards, dones, extras)


        states = next_states

        if torch.any(dones):
            #logging
            update_ma_tracker(params, train_ma_tracker, extras)

        if train_clock.get('frame') % params.rl_params.log_frames == 0 and train_clock.get('frame') >= params.rl_params.init_random_frames:

            episode_ma_returns_dict = get_ma_tracker_avg(params, train_ma_tracker)
            episode_returns_dict = get_sim_returns(params, extras)
            if wandb_session:
                wandb_dict =  episode_ma_returns_dict | episode_returns_dict
                wandb_dict['frame'] = train_clock.get('frame')
                wandb_session.log(wandb_dict)

            logger.info(f"{TRAINING_STR}  instance: {int(train_clock.get('frame') / params.rl_params.frames_per_batch)}")
            for key, value in episode_returns_dict.items():
                logger.info(f"{TRAINING_STR} : Frame: {train_clock.get('frame')} - {key}: {value:.4f}")

            if agent.started_training:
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
        


        if train_clock.get('frame') % params.rl_params.save_trainer_interval == 0 and train_clock.get('frame') >= params.rl_params.init_random_frames:
            agent.save() # Saves only the weights           
           
        if train_clock.get('frame') % params.rl_params.evaluation_interval == 0 and train_clock.get('frame') >= params.rl_params.init_random_frames:
            eval_func(agent, eval_env, eval_ma_tracker, eval_clock, params, logger, wandb_session, TRAINING_STR)
            
    
    agent.save()
    train_env.stop_recording()
    logger.info(f"{TRAINING_STR}  : Frame: {train_clock.get('frame')} - Training Finished {SUCCESS_STR}" )

    directory = params.paths.training_metrics
    base_name = f"{params.rl_params.scenario_name}_rf_{params.rl_params.init_random_frames}"
    plot_numpy_file(directory, f"MEAN_CUM_REWS_{base_name}",
                            title=f"Mean Cumulative Rewards - {params.rl_params.scenario_name}")
    plot_numpy_file(directory, f"STD_CUM_REWS_{base_name}",
                        title=f"Std Cumulative Rewards - {params.rl_params.scenario_name}")

    