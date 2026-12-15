"""
Algorithm comparison evaluation — runs a full evaluation instance (like
`eval_coord_layer_test_env_data.py`) while additionally recording, per
episode: robot-to-robot distances, obstacle distances, cloth strain
(via `env.cloth.strain`, see `env/*/cloth_manager.py:ClothStrainTracker`),
success/collision outcome, and the rover trajectory.

Results are aggregated with `ComparisonBuffer` (comparison_recorder.py) and
saved under `<evaluation_metrics>/comparisons/<comparison_name>/`, so several
algorithms/checkpoints can be evaluated with different `--comparison_name`
values and compared side by side afterwards.

A run is marked successful when the leader reaches the goal (the episode's
`done` flag) AND no collision was ever flagged during that episode.
"""

import os
from pickle import TRUE

import torch
from tqdm import tqdm
from types import SimpleNamespace as SN

from lib.registry import EXPERIMENT_EVAL_REGISTRY
from lib.constants import EVAL_STR, TRAINING_STR
from lib.core_utils import initialize_system
from lib.utils import get_agent_class
from params import params_config
from experiment.RL_leader_and_PPO.coord_layer_train import CoordinationConfig, coordinate_multi_robot
from experiment.RL_leader_and_PPO.comparison_recorder import ComparisonBuffer, EpisodeStats


def init_rl_leader(params, logger, train_clock):
    # See eval_coord_layer_test_env.py for the full explanation of this fallback.
    leader = getattr(params, 'leader', None)

    args = SN()
    args.exp_name = leader.exp_name if leader else "cloth_transport_leader_ppo"
    args.eval = True
    args.log_level = "INFO"
    args.genesis_log_level = "WARNING"
    args.genesis_vis = False
    args.genesis_params = leader.genesis_params if leader else "cloth_transport_genesis_params.yaml"
    args.rl_params = leader.rl_params if leader else "cloth_transport_rl_ppo_continuous_params.yaml"
    args.checkpoint = leader.checkpoint if leader else 100
    args.continue_training = False
    args.use_wandb = False
    args.weights_dir = leader.weights_dir if leader else "pretrained/portable_leader"
    leader_logger, leader_paths = initialize_system(args)
    leader_params = params_config(args, leader_logger, leader_paths)
    leader_params.device = params.device
    leader_agent_class = get_agent_class(leader_params, logger)
    leader_agent = leader_agent_class(leader_params, logger, train_clock, 'eval')
    return leader_agent


def process_formation_states(params, leader_agent, agent, states):
    n_envs = params.rl_params.n_env_eval
    n_agents = params.rl_params.num_agents_eval
    n_states = params.rl_params.n_states
    n_actions = params.rl_params.n_actions

    states_3d = states.view(n_envs, n_agents, n_states)

    leader_states = states_3d[:, 0, :]
    indices = [5, 6, 7, 11, 12]
    values = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=leader_agent.device)
    leader_states[:, indices] = values

    follower_states = states_3d[:, 1:, :].reshape(-1, n_states)

    leader_actions = leader_agent.act(leader_states, training=False)
    follower_actions = agent.act(follower_states, training=False)

    actions_3d = torch.zeros((n_envs, n_agents, n_actions), device=states.device)
    actions_3d[:, 0, :] = leader_actions
    actions_3d[:, 1:, :] = follower_actions.view(n_envs, n_agents - 1, n_actions)

    return actions_3d.view(n_envs * n_agents, n_actions)


def process_formation_states_leaders(params, leader_agent, agent, states):
    n_envs = params.rl_params.n_env_eval
    n_agents = params.rl_params.num_agents_eval
    n_states = params.rl_params.n_states
    n_actions = params.rl_params.n_actions

    states_3d = states.view(n_envs, n_agents, n_states)

    leader_states = states_3d[:, :, :]
    indices = [5, 6, 7, 11, 12]
    values = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=leader_agent.device)
    leader_states[:,:, indices] = values

    leader_actions = leader_agent.act(leader_states, training=False)

    actions_3d = torch.zeros((n_envs, n_agents, n_actions), device=states.device)
    actions_3d[:, :, :] = leader_actions.view(n_envs, n_agents, n_actions)

    return actions_3d.view(n_envs * n_agents, n_actions)


def init_coord_layer(params, env, process_formation_states_func, leader_agent, follower_agent):
    init_distances = env.rover_mngr.get_rover_2_rover_distance(mode='2d')
    n_agents = params.rl_params.num_agents_eval
    n_leaders = 1
    n_followers = n_agents - 1

    leaders = torch.zeros(n_leaders, dtype=torch.long)
    followers = torch.ones(n_followers, dtype=torch.long)
    robot_types = torch.cat([leaders, followers])

    coord_mngr = CoordinationConfig()
    coord_mngr.set_initial_distances(init_distances)
    coord_mngr.set_robot_types(robot_types)
    coord_mngr.set_process_formation_states_func(process_formation_states_func)
    coord_mngr.set_leader_agent(leader_agent)
    coord_mngr.set_follower_agent(follower_agent)
    coord_mngr.set_params(params)
    coord_mngr.set_num_agents(n_agents)
    coord_mngr.set_num_envs(params.rl_params.n_env_eval)
    return coord_mngr


@EXPERIMENT_EVAL_REGISTRY.register("RL_leader_PPOEval_Comparison")
def comparison_eval_agent(agents,
                           eval_env,
                           eval_ma_tracker,
                           eval_clock,
                           params,
                           logger,
                           wandb_session=None,
                           mode_str=EVAL_STR):
    """
    Evaluates `agents` on `eval_env` for `num_test_episodes` episodes, recording
    the metrics needed to compare this run against other algorithms/checkpoints:
    robot/obstacle distances, cloth strain, success rate, and trajectory plots.

    Results are stored under `<evaluation_metrics>/comparisons/<params.comparison_name>/`.
    """
    if mode_str == TRAINING_STR:
        agent, leader_agent = agents
    else:
        agent = agents
        leader_agent = init_rl_leader(params, logger, eval_clock)

    eval_clock.tick('instance')
    eval_clock.reset()

    comparison_name = getattr(params, 'comparison_name', None) or params.rl_params.algorithm
    out_dir = os.path.join(params.paths.evaluation_metrics, "comparisons", comparison_name)
    os.makedirs(out_dir, exist_ok=True)

    logger.info(f"{mode_str}: Starting Comparison Evaluation '{comparison_name}' -- "
                f"Instance:{eval_clock.get('instance')}")

    eval_env.start_recording()

   
    coord_mngr = init_coord_layer(params, eval_env, process_formation_states, leader_agent, agent)
    # PORTABLE = leader-follower policies + coordination layer (coordinate: True);
    # Leader-Follower ablation / Leaders baseline = policies only (coordinate: False, the default).
    coordinate = bool(getattr(params.rl_params, 'coordinate', False))
    logger.info(f"{mode_str}: coordination layer {'ON' if coordinate else 'OFF'}")

    N_EPISODES = eval_clock.get(unit='max_episodes')
    buffer = ComparisonBuffer(name=comparison_name)

    has_strain = eval_env.entities_cfg.cloth.visualize and eval_env.cloth.strain is not None

    if has_strain:
        # Topology and rest layout are fixed for the whole run (same mesh every
        # episode), so this only needs recording once -- used by
        # plot_strain_spatial_map() (idea #5) to place the aggregate per-edge
        # strain onto the cloth's reference particle layout.
        strain_tracker = eval_env.cloth.strain
        rest_positions = strain_tracker.cloth_entity.get_particles_pos(envs_idx=[0])
        if rest_positions.dim() == 3:
            rest_positions = rest_positions[0]
        buffer.set_strain_topology(
            edges=strain_tracker.edges.cpu().numpy(),
            reference_positions=rest_positions.detach().cpu().numpy(),
        )

    pbar = tqdm(total=N_EPISODES, desc=f"Comparison[{comparison_name}] Episodes")

    with torch.no_grad():
        for episode in range(N_EPISODES):
            eval_obs = eval_env.reset()

            min_robot_dist_steps = []
            max_robot_dist_steps = []
            min_obs_dist_steps = []
            collided = False

            while (eval_env._temp_target_distance[0] > params.rl_params.reward.distances.goal).all():
                eval_clock.tick('t')
                curr_distances = eval_env.rover_mngr.get_rover_2_rover_distance(mode='2d')
                eval_actions_mean, coord_info = coordinate_multi_robot(
                    eval_env, eval_obs, curr_distances, coord_mngr, coordinate
                )
                eval_obs, dones = eval_env.step(eval_actions_mean)

                collision_flags = eval_env.get_collision_idx()
                if collision_flags.any() if torch.is_tensor(collision_flags) else collision_flags:
                    collided = True

                if "min_robot_dist" in coord_info:
                    min_robot_dist_steps.append(coord_info["min_robot_dist"][0].detach().cpu())
                if "max_robot_dist" in coord_info:
                    max_robot_dist_steps.append(coord_info["max_robot_dist"][0].detach().cpu())
                if "min_obs_dist" in coord_info:
                    min_obs_dist_steps.append(coord_info["min_obs_dist"][0].detach().cpu())

                if dones:
                    break

            eval_clock.tick('epi')

            done_flags = eval_env.get_done_idx()
            reached_goal = bool(done_flags.any()) if torch.is_tensor(done_flags) else bool(done_flags)
            success = reached_goal and not collided

            strain_history = None
            if has_strain:
                strain_history = eval_env.cloth.strain.get_strain_history(env_idx=0)  # [T, n_edges]

            stats = EpisodeStats.from_episode(
                min_robot_dist_steps=torch.stack(min_robot_dist_steps) if min_robot_dist_steps else None,
                max_robot_dist_steps=torch.stack(max_robot_dist_steps) if max_robot_dist_steps else None,
                min_obs_dist_steps=torch.stack(min_obs_dist_steps) if min_obs_dist_steps else None,
                strain_history=strain_history,
                success=success,
                collided=collided,
            )
            buffer.commit(stats)

            if has_strain:
                # Feeds the pooled strain distribution (idea #1) and the
                # aggregate spatial strain map (idea #5) accumulators.
                buffer.add_strain_episode(strain_history)

            # ── trajectory plot for this episode ──────────────────────────────
            eval_env.path_tracker.plot(
                env_idx=0,
                filename=f"{comparison_name}_ep{episode}_trajectory",
                show=False,
                title=f"Trajectory - {comparison_name} - Episode {episode}",
                show_steps=False,
                show_formation=True,
                formation_every_n=100,
            )
            eval_env.path_tracker.save(filename=f"{comparison_name}_ep{episode}_trajectory", env_idx=0)

            if has_strain:
                eval_env.save_strain_results(
                    filename=f"{comparison_name}_ep{episode}_strain", env_idx=0, show=False,
                    title=f"Cloth Strain - {comparison_name} - Episode {episode}",
                )

            pbar.update(1)

    eval_env.stop_recording()

    summary = buffer.save(out_dir, filename=comparison_name)

    # ── strain distribution plots, aggregated across all episodes ────────────
    if has_strain:
        buffer.plot_strain_distribution(out_dir, filename=f"{comparison_name}_strain_distribution")
        buffer.plot_episode_strain_boxplot(out_dir, filename=f"{comparison_name}_strain_boxplot")
        buffer.plot_strain_spatial_map(out_dir, filename=f"{comparison_name}_strain_spatial_map")
        buffer.plot_strain_by_outcome(out_dir, filename=f"{comparison_name}_strain_by_outcome")

    report = buffer.to_text_report()
    logger.info("\n" + report)

    with open(os.path.join(out_dir, f"{comparison_name}_report.txt"), "w") as f:
        f.write(report)

    latex = buffer.to_latex_table(caption=f"Comparison results — {comparison_name}")
    with open(os.path.join(out_dir, f"{comparison_name}_table.tex"), "w") as f:
        f.write(latex)

    if wandb_session:
        wandb_session.log({f"comparison/{k}": v for k, v in summary.items() if isinstance(v, (int, float))})

    logger.info(f"{mode_str}: Comparison evaluation '{comparison_name}' done -> {out_dir}")

    return summary


def replot_from_disk(directory: str, comparison_name: str, show: bool = False):
    """
    Regenerates the strain distribution plots (pooled histogram, per-episode
    boxplot, aggregate spatial map, outcome breakdown) purely from a saved
    comparison run -- no simulator, agent, or registry involved. Requires
    that `comparison_eval_agent` above already ran and wrote
    `<directory>/<comparison_name>_episodes.npz` (+ `_strain_raw.npz`).

    Example:
        python -c "
        from experiment.RL_leader_and_PPO.eval_comparison import replot_from_disk
        replot_from_disk('logs/<run>/evaluation/metrics/comparisons/<comparison_name>',
                          '<comparison_name>')
        "
    """
    buffer = ComparisonBuffer.load(directory, filename=comparison_name, name=comparison_name)

    paths = [
        buffer.plot_strain_distribution(directory, filename=f"{comparison_name}_strain_distribution", show=show),
        buffer.plot_episode_strain_boxplot(directory, filename=f"{comparison_name}_strain_boxplot", show=show),
        buffer.plot_strain_spatial_map(directory, filename=f"{comparison_name}_strain_spatial_map", show=show),
        buffer.plot_strain_by_outcome(directory, filename=f"{comparison_name}_strain_by_outcome", show=show),
    ]

    for p in paths:
        if p is None:
            print("replot_from_disk: skipped a plot (no strain data was saved for this run)")

    return buffer


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Regenerate strain distribution plots from a saved comparison run, offline."
    )
    parser.add_argument("directory", type=str, help="Directory containing <comparison_name>_episodes.npz")
    parser.add_argument("comparison_name", type=str, help="The comparison run's name (its file prefix)")
    parser.add_argument("--show", action="store_true", help="Also display the plots interactively")
    args = parser.parse_args()

    replot_from_disk(args.directory, args.comparison_name, show=args.show)
