import numpy as np
import torch
from types import SimpleNamespace as SN

from lib.registry import EXPERIMENT_EVAL_REGISTRY
from lib.constants import EVAL_STR, TRAINING_STR
from lib.core_utils import update_ma_tracker, get_ma_tracker_avg, append_to_numpy, plot_numpy_file, initialize_system
from lib.utils import get_agent_class 
from params import params_config
from experiment.RL_leader_and_PPO.coord_layer import CoordinationConfig, coordinate_multi_robot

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

def process_formation_states(params, leader_agent, agent, states, env):
    n_envs = params.rl_params.n_env_eval
    n_agents = params.rl_params.num_agents_eval
    n_states = params.rl_params.n_states
    n_actions = params.rl_params.n_actions

    states_3d = states.view(n_envs, n_agents, n_states)  # Reshape to [M, N, L] (e.g., [3, 4, 6])

    # Leader is index 0 in the N dimension
    leader_states = states_3d[:, 0, :]           # Shape: [M, L] (e.g., [3, 6])
    indices =  [5, 6, 7, 11, 12]
    values = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=leader_agent.device)

    leader_states[:, indices] = values

    follower_states = states_3d[:, 1:, :].reshape(-1, n_states)  # Shape: [M*(N-1), L] (e.g., [9, 6])

    positions = env.rover_mngr.get_rovers_pos(to_tensor=True, mode='2d')
    leader_pos = positions[0][0].unsqueeze(0)
    rovers_distances = env.rover_mngr.get_rover_2_rover_distance(mode='2d')
    leader_distance = rovers_distances[0][0][1:]
    angle_2_leader = env._get_angle_to_feature(leader_pos)/torch.pi
    follower_states[:,3] = leader_distance
    follower_states[:,4] = angle_2_leader[0,1:].squeeze(-1)

    # Process through separate networks
    leader_actions = leader_agent.act(leader_states, training=False)      # Expected: [M, A]
    follower_actions = agent.act(follower_states, training=False) # Expected: [M*(N-1), A]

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


def init_coord_layer(params, env, process_formation_states_func, leader_agent, follower_agent):
    init_distances = env.rover_mngr.get_rover_2_rover_distance(mode='2d')[0] #get the first env distances only testing in one env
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
    return coord_mngr

@EXPERIMENT_EVAL_REGISTRY.register("RL_leader_PPOEval_Coord_layer")
def default_eval_agent(agents,
                       eval_env, 
                       eval_ma_tracker, 
                       eval_clock, 
                       params, 
                       logger, 
                       wandb_session = None, 
                       mode_str = EVAL_STR):
        
        if mode_str == TRAINING_STR:
            agent, leader_agent = agents
        else:
            agent = agents
            leader_agent = init_rl_leader(params, logger, eval_clock)

        
            
        
        eval_clock.tick('instance')
        eval_clock.reset()

        logger.info(f"{mode_str}:  Starting Evaluation -- Instance:{eval_clock.get('instance')}")

        eval_env.start_recording()
        coord_mngr = init_coord_layer(params, eval_env, process_formation_states, leader_agent, agent)
        coordinate = True 

        cum_rew = np.zeros([eval_clock.get('max_episodes')])
        with torch.no_grad():
            for episode in range(eval_clock.get(unit='max_episodes')):
                eval_dones = [False]
                eval_obs = eval_env.reset()
                eval_cum_rew = 0
                while not any(eval_dones) and eval_clock.get('frame') < eval_clock.get('max_frame'):
                    eval_clock.tick('t')
                    curr_distances = eval_env.rover_mngr.get_rover_2_rover_distance(mode='2d')
                    eval_actions_mean, coord_info = coordinate_multi_robot(eval_env, eval_obs,curr_distances, coord_mngr,coordinate)
                    # eval_actions_mean = process_formation_states(params, leader_agent, agent, eval_obs)
                    # eval_actions_mean = agent.act(eval_obs,training=False) #returns the mean of the distribution
                    eval_obs, eval_rews, eval_dones, eval_info = eval_env.step(eval_actions_mean)
                    eval_cum_rew += (params.rl_params.reward_scaling * torch.sum(eval_rews, dim=0)).item() #If using more than 1 rl agent sum across agents to get the episode return
                    cum_rew[episode] = eval_cum_rew

                eval_clock.tick('epi') 

                logger.info(f"Time steps in eval episode {eval_clock.get('epi')} : {eval_clock.get('frame')}. - Return: {eval_info.episode.env_return}")
                
                update_ma_tracker(params, eval_ma_tracker, eval_info)

                eval_env.trajectory_recorder.plot_trajectories(figure_title=f"Tracer Trajectory Eval: {eval_clock.get('instance')} EP: {eval_clock.get('epi')}",
                                                                show_plot=False,
                                                                file_name=f"{eval_clock.get('instance')}_ckpt_{episode}_ep")
    
                eval_env.trajectory_recorder.save_data(filename=f"{eval_clock.get('instance')}_ckpt_{episode}_ep")
        
        mean_cum_rew = np.mean(cum_rew)
        std_cum_rew = np.std(cum_rew)

        if wandb_session:
            eval_wandb_dict = get_ma_tracker_avg(params, eval_ma_tracker)
            eval_wandb_dict['eval_return'] = mean_cum_rew
            eval_wandb_dict['eval_instance'] = eval_clock.get('instance')
            wandb_session.log(eval_wandb_dict)

        logger.info("\n-------------------------------------------\n")
        logger.info(f"{mode_str}: Cumulative Reward: mean is {mean_cum_rew} and std is {std_cum_rew}")
        logger.info(f"{mode_str}: Evaluation instance {eval_clock.get('instance')}")
        logger.info("\n-------------------------------------------\n")


        path_map = {
            TRAINING_STR: params.paths.training_metrics,
            EVAL_STR: params.paths.evaluation_metrics
        }

        directory = path_map[mode_str]

        base_name = f"{params.rl_params.scenario_name}_rf_{params.rl_params.algorithm}"
    
        append_to_numpy(directory, f"MEAN_CUM_REWS_{base_name}", mean_cum_rew)
        append_to_numpy(directory, f"STD_CUM_REWS_{base_name}", std_cum_rew)
        
        eval_env.stop_recording()

        if mode_str == EVAL_STR:
            plot_numpy_file(directory, f"MEAN_CUM_REWS_{base_name}",
                            title=f"Mean Cumulative Rewards - {params.rl_params.scenario_name}")
            plot_numpy_file(directory, f"STD_CUM_REWS_{base_name}",
                            title=f"Std Cumulative Rewards - {params.rl_params.scenario_name}")




 