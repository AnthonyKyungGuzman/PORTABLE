"""
Algorithm comparison evaluation for the fully decentralized-execution MAPPO
experiment (see train.py/eval.py in this folder) -- the MAPPO counterpart of
`experiment/RL_leader_and_PPO/eval_comparison.py`, recording exactly the same
metrics: robot-to-robot distances, obstacle distances, cloth strain (via
`env.cloth.strain`, see `env/*/cloth_manager.py:ClothStrainTracker`),
success/collision outcome, and the rover trajectory, aggregated with the same
`ComparisonBuffer` (see `experiment/RL_leader_and_PPO/comparison_recorder.py`)
and saved under `<evaluation_metrics>/comparisons/<comparison_name>/` so this
run can be compared directly against the leader/follower approaches.

Unlike the leader/follower version, there is no leader agent to load and no
coordination layer: `has_rl_leader: False` (see
`cloth_transport_rl_mappo_continuous_params_decentralized_eval.yaml`) means
every rover in the formation is RL-controlled by the single MAPPO instance
peer-to-peer, exactly as `MAPPO_DecentralizedEval` (eval.py in this folder)
already drives it -- `agent.act(states)` -> `eval_env.step(actions)` directly,
no `coordinate_multi_robot`/`CoordinationConfig`, no `init_rl_leader`.

A run is marked successful when the formation reaches the goal (the episode's
`done` flag) AND no collision was ever flagged during that episode.
"""

import os

import torch
from tqdm import tqdm

from lib.registry import EXPERIMENT_EVAL_REGISTRY
from lib.constants import EVAL_STR, TRAINING_STR
from experiment.RL_leader_and_PPO.comparison_recorder import ComparisonBuffer, EpisodeStats


def compute_distance_stats(eval_env, current_distances: torch.Tensor) -> dict:
    """
    Per-env distance statistics at the current timestep, decentralized-MAPPO
    version of `coord_layer_train.compute_distance_stats` -- no coordination
    layer/state-vector parsing needed since every agent is RL-controlled
    directly, so obstacle clearance is read straight from the env's own
    per-rover-per-obstacle distance buffer.

    Args:
        eval_env: the ClothTransportContinuousActionsEnvTest(/Diamond) instance.
        current_distances: (n_envs, n_agents, n_agents), diagonal = inf.

    Returns:
        dict with "min_robot_dist", "max_robot_dist", "min_obs_dist"
        (each (n_envs,) float; min_obs_dist is inf where obstacles are disabled).
    """
    n_envs = current_distances.shape[0]

    dist_flat = current_distances.view(n_envs, -1)
    min_robot_dist = dist_flat.min(dim=1).values

    dist_flat_finite = dist_flat.clone()
    dist_flat_finite[dist_flat_finite == float("inf")] = -float("inf")
    max_robot_dist = dist_flat_finite.max(dim=1).values

    if eval_env.obstacles_enabled:
        # (n_envs, n_agents, n_obstacles) -> closest obstacle to any rover, per env
        min_obs_dist = eval_env._temp_obstacles_distance.reshape(n_envs, -1).min(dim=1).values
    else:
        min_obs_dist = torch.full((n_envs,), float("inf"))

    return {
        "min_robot_dist": min_robot_dist,
        "max_robot_dist": max_robot_dist,
        "min_obs_dist": min_obs_dist,
    }


@EXPERIMENT_EVAL_REGISTRY.register("MAPPO_DecentralizedEval_Comparison")
def mappo_decentralized_comparison_eval_agent(agent,
                                               eval_env,
                                               eval_ma_tracker,
                                               eval_clock,
                                               params,
                                               logger,
                                               wandb_session=None,
                                               mode_str=EVAL_STR):
    """
    Evaluates `agent` (a single decentralized MAPPO instance controlling every
    rover) on `eval_env` for `num_test_episodes` episodes, recording the
    metrics needed to compare this run against other algorithms/checkpoints:
    robot/obstacle distances, cloth strain, success rate, and trajectory plots.

    Results are stored under `<evaluation_metrics>/comparisons/<params.comparison_name>/`.
    """
    eval_clock.tick('instance')
    eval_clock.reset()

    comparison_name = getattr(params, 'comparison_name', None) or params.rl_params.algorithm
    out_dir = os.path.join(params.paths.evaluation_metrics, "comparisons", comparison_name)
    os.makedirs(out_dir, exist_ok=True)

    logger.info(f"{mode_str}: Starting Comparison Evaluation (MAPPO, decentralized, no leader) "
                f"'{comparison_name}' -- Instance:{eval_clock.get('instance')}")

    eval_env.start_recording()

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

                eval_actions = agent.act(eval_obs, training=False)
                eval_obs, dones = eval_env.step(eval_actions)

                collision_flags = eval_env.get_collision_idx()
                if collision_flags.any() if torch.is_tensor(collision_flags) else collision_flags:
                    collided = True

                curr_distances = eval_env.rover_mngr.get_rover_2_rover_distance(mode='2d')
                dist_stats = compute_distance_stats(eval_env, curr_distances)
                min_robot_dist_steps.append(dist_stats["min_robot_dist"][0].detach().cpu())
                max_robot_dist_steps.append(dist_stats["max_robot_dist"][0].detach().cpu())
                min_obs_dist_steps.append(dist_stats["min_obs_dist"][0].detach().cpu())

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
    that `mappo_decentralized_comparison_eval_agent` above already ran and
    wrote `<directory>/<comparison_name>_episodes.npz` (+ `_strain_raw.npz`).

    Example:
        python -c "
        from experiment.MAPPO_Decentralized.eval_comparison import replot_from_disk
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
        description="Regenerate strain distribution plots from a saved MAPPO comparison run, offline."
    )
    parser.add_argument("directory", type=str, help="Directory containing <comparison_name>_episodes.npz")
    parser.add_argument("comparison_name", type=str, help="The comparison run's name (its file prefix)")
    parser.add_argument("--show", action="store_true", help="Also display the plots interactively")
    args = parser.parse_args()

    replot_from_disk(args.directory, args.comparison_name, show=args.show)
