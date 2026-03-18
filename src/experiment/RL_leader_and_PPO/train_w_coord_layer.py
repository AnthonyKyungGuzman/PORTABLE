from tqdm import tqdm
import torch
import math
import time
from types import SimpleNamespace as SN
import copy


from lib.registry import EXPERIMENT_TRAIN_REGISTRY

from lib.constants import FIRE_STR, TRAINING_STR, SUCCESS_STR, FIRE_STR
from lib.core_utils import update_ma_tracker, get_ma_tracker_avg, get_sim_returns, plot_numpy_file, initialize_system
from lib.utils import get_agent_class 
from params import params_config

from experiment.RL_leader_and_PPO.coord_layer_train import CoordinationConfig, coordinate_multi_robot

 
def init_rl_leader(params, logger, train_clock):
    args = SN()
    args.exp_name = "cloth_transport_leader_ppo"
    args.eval = True
    args.log_level = "INFO"
    args.genesis_log_level = "WARNING"
    args.genesis_vis = False
    args.genesis_params = "cloth_transport_genesis_params.yaml"
    args.rl_params = "cloth_transport_rl_ppo_continuous_params.yaml"
    args.checkpoint = 100
    args.continue_training = False
    args.use_wandb = False
    args.weights_dir = "2026_03_06_114449-cloth_transport_rl_ppo_leader_rew_target_obs_smooth_nav"
    leader_logger, leader_paths= initialize_system(args)
    leader_params = params_config(args, leader_logger, leader_paths)
    leader_params.device = params.device
    leader_agent_class = get_agent_class(leader_params, logger)
    leader_agent = leader_agent_class(leader_params, logger, train_clock, 'eval')
    return leader_agent


def process_formation_states(params, leader_agent, agent, states):
    n_envs = params.rl_params.n_env
    n_agents = params.rl_params.n_agents
    n_states = params.rl_params.n_states
    n_actions = params.rl_params.n_actions

    states_3d = states.view(n_envs, n_agents, n_states)  # Reshape to [M, N, L] (e.g., [3, 4, 6])

    # Leader is index 0 in the N dimension
    leader_states = states_3d[:, 0, :]           # Shape: [M, L] (e.g., [3, 6])
    indices = [5, 6, 7, 11, 12]
    values = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=leader_agent.device)

    leader_states[:, indices] = values

    follower_states = states_3d[:, 1:, :].reshape(-1, n_states)  # Shape: [M*(N-1), L] (e.g., [9, 6])

    # Process through separate networks
    leader_actions = leader_agent.act(leader_states,training=False)      # Expected: [M, A]
    follower_actions = agent.act(follower_states) # Expected: [M*(N-1), A]

    # Re-assemble into (M, N, A)
    actions_3d = torch.zeros((n_envs, n_agents, n_actions), device=states.device)

    # Place leaders back in index 0
    actions_3d[:, 0, :] = leader_actions

    # Place followers back in indices 1 to N-1
    # Reshape follower_actions to [M, N-1, A] to match the slice
    actions_3d[:, 1:, :] = follower_actions.view(n_envs, n_agents - 1, n_actions)
   

    # 6. Final Flattening back to [M*N, A]
    actions = actions_3d.view(n_envs * n_agents, n_actions)

    return actions

def get_follower_tuple(params, next_states, rewards, dones, extras):
    n_envs = params.rl_params.n_env
    n_agents = params.rl_params.n_agents
    n_states = params.rl_params.n_states


    next_states_3d = next_states.view(n_envs, n_agents, n_states)  # Reshape to [M, N, L] (e.g., [3, 4, 6])
    rewards_3d = rewards.view(n_envs, n_agents)
    dones_3d = dones.view(n_envs, n_agents)

    follower_tuple = SN()
    follower_tuple.next_states = next_states_3d[:, 1:, :].reshape(-1, next_states.shape[-1])  # Shape: [M*(N-1), L]
    follower_tuple.rewards = rewards_3d[:, 1:].reshape(-1)  # Shape: [M*(N-1)]
    follower_tuple.dones = dones_3d[:, 1:].reshape(-1)  # Reshape extras for followers if needed, or keep as is if they are the same for all agents
    extras_copy = copy.deepcopy(extras)
    extras_copy.times_out = extras_copy.times_out.view(n_envs, n_agents)[:, 1:].reshape(-1)
    follower_tuple.extras = extras_copy  # Assuming extras are the same for all agents, otherwise reshape as needed
    return follower_tuple #TODO: check extras 



def init_coord_layer(params, env, process_formation_states_func, leader_agent, follower_agent):
    init_distances = env.rover_mngr.get_rover_2_rover_distance(mode='2d')
    n_agents = params.rl_params.n_agents
    n_leaders = 1
    n_followers = n_agents - 1

    # Create zeros for leaders and ones for followers
    leaders = torch.zeros(n_leaders, dtype=torch.long)
    followers = torch.ones(n_followers, dtype=torch.long)

    robot_types = torch.cat([leaders, followers]) # 0 = leader, 1 = follower

    coord_mngr = CoordinationConfig()
    coord_mngr.set_initial_distances(init_distances)
    coord_mngr.set_robot_types(robot_types)
    coord_mngr.set_process_formation_states_func(process_formation_states_func)
    coord_mngr.set_leader_agent(leader_agent)
    coord_mngr.set_follower_agent(follower_agent)
    coord_mngr.set_params(params)
    coord_mngr.set_num_agents(n_agents)
    coord_mngr.set_num_envs(params.rl_params.n_env)
  
    return coord_mngr


def eval_agent(agents, eval_func, eval_env, eval_ma_tracker, eval_clock, params, logger, wandb_session, mode_str = TRAINING_STR):
    agent, leader_agent = agents
    agent.eval_mode()
    eval_func(agents, eval_env, eval_ma_tracker, eval_clock, params, logger, wandb_session, mode_str)
    agent.train_mode()

@EXPERIMENT_TRAIN_REGISTRY.register("RL_leader_PPOTrain_w_CoordLayer")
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

    leader_agent = init_rl_leader(params, logger, train_clock)
   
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

    coord_mngr = init_coord_layer(params, train_env, process_formation_states, leader_agent, agent)
    coordinate = True 

    for i in tqdm(range(train_clock.get(unit='max_frame'))): #in this case max_frame is the total number of iterations
        train_clock.tick('t')
        
        start = time.time()
        # Rollout
        with torch.inference_mode():
            for _ in range(params.rl_params.max_steps_per_episode):
                curr_distances = train_env.rover_mngr.get_rover_2_rover_distance(mode='2d')
                actions, coord_info = coordinate_multi_robot(train_env, states, curr_distances, coord_mngr, coordinate)

                # actions = process_formation_states(params, leader_agent, agent, states)
                # Sample actions
                # actions = agent.act(states)
                # actions = torch.zeros_like(actions) #TODO remove, just for testing
                # actions[0,0] = 0 #TODO remove, just for testing
                # Step the environment
                next_states, rewards, dones, extras = train_env.step(actions)
                follower_tuple = get_follower_tuple(params, next_states, rewards, dones, extras)

                # Process the step
                agent.process_env_step(follower_tuple.next_states, follower_tuple.rewards, follower_tuple.dones, follower_tuple.extras)
                
                if torch.any(dones):
                    #logging
                    update_ma_tracker(params, train_ma_tracker, extras)
                
                states = next_states

            stop = time.time()
            collect_time = stop - start
            start = stop

            # Compute returns
            agent.compute_returns(follower_tuple.next_states)
        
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
            agents = (agent, leader_agent)
            eval_agent(agents, eval_func, eval_env, eval_ma_tracker, eval_clock, params, logger, wandb_session,TRAINING_STR)
            eval_env.curriculum_learning_update()
            
    
    agent.save()
    agents = (agent, leader_agent)
    eval_agent(agents, eval_func, eval_env, eval_ma_tracker, eval_clock, params, logger, wandb_session,TRAINING_STR)
    train_env.stop_recording()
    logger.info(f"{TRAINING_STR}  : Frame: {train_clock.get('frame')} - Training Finished {SUCCESS_STR}" )

    directory = params.paths.training_metrics
    base_name = f"{params.rl_params.scenario_name}_rf_{params.rl_params.algorithm}"
    plot_numpy_file(directory, f"MEAN_CUM_REWS_{base_name}",
                            title=f"Mean Cumulative Rewards - {params.rl_params.scenario_name}")
    plot_numpy_file(directory, f"STD_CUM_REWS_{base_name}",
                        title=f"Std Cumulative Rewards - {params.rl_params.scenario_name}")

