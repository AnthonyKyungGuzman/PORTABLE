# Evaluation loop for the fully decentralized-execution MAPPO experiment (see train.py in this
# folder). No leader agent is loaded and no coordination layer is used: `agent` alone drives
# every rover in the formation. Registered under its own name (MAPPO_DecentralizedEval) so this
# experiment stays independent of Ctrl_&_PPO / RL_leader_and_PPO / Default.

import numpy as np
import torch

from lib.registry import EXPERIMENT_EVAL_REGISTRY
from lib.constants import EVAL_STR, TRAINING_STR
from lib.core_utils import update_ma_tracker, get_ma_tracker_avg, append_to_numpy, plot_numpy_file


@EXPERIMENT_EVAL_REGISTRY.register("MAPPO_DecentralizedEval")
def mappo_decentralized_eval_agent(agent,
                                    eval_env,
                                    eval_ma_tracker,
                                    eval_clock,
                                    params,
                                    logger,
                                    wandb_session=None,
                                    mode_str=EVAL_STR):

    eval_clock.tick('instance')
    eval_clock.reset()

    logger.info(f"{mode_str}:  Starting Evaluation (MAPPO, decentralized, no leader) -- Instance:{eval_clock.get('instance')}")

    eval_env.start_recording()

    cum_rew = np.zeros([eval_clock.get('max_episodes')])
    with torch.no_grad():
        for episode in range(eval_clock.get(unit='max_episodes')):
            eval_dones = [False]
            eval_obs = eval_env.reset()
            eval_cum_rew = 0
            while not any(eval_dones) and eval_clock.get('frame') < eval_clock.get('max_frame'):
                eval_clock.tick('t')
                eval_actions_mean = agent.act(eval_obs, training=False)  # returns the mean of the distribution
                eval_obs, eval_rews, eval_dones, eval_info = eval_env.step(eval_actions_mean)
                eval_cum_rew += (params.rl_params.reward_scaling * torch.sum(eval_rews, dim=0)).item()  # sum across all co-trained agents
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
