import os
from copy import deepcopy

import numpy as np

from eval import eval
from train import train
from lib.core_utils import (initialize_system, system_config,
                             save_seed_confidence_interval, plot_seed_confidence_interval)
from lib.utils import get_agent_class, get_env_class
from lib.constants import TRAINING_STR, EVAL_STR, PROJECT_NAME, ROCKET_STR, SUCCESS_STR, WARNING_STR
from params import parse_args, params_config

import genesis as gs  # Import Genesis at the top level to ensure it's available for cleanup

#To register all the agents, envs and experiment functions
import RL
import env
import experiment


def _wandb_init(params):
    import wandb
    num_envs = params.rl_params.n_env_eval if params.eval else params.rl_params.n_env
    group_str = EVAL_STR if params.eval else TRAINING_STR
    return wandb.init(project= PROJECT_NAME, 
                name= "MAPPO" + params.genesis_params.env_name,
                group=group_str[:-2],
                config={"num_envs":num_envs},
                dir=params.paths.root
                )


def _run(args):
    """
    Runs a single training/eval session end to end: config load -> agent/env resolution ->
    train() or eval(). This is exactly what `main()` used to do on its own; it is now also
    the building block `run_pipeline()` calls twice (once for the leader, once for the follower).
    """
    logger, paths = initialize_system(args)

    params = params_config(args, logger, paths)

    system_config(params, logger)

    wandb_session = None
    if params.use_wandb:
        wandb_session = _wandb_init(params)

    agent_class = get_agent_class(params, logger)
    env_class = get_env_class(params, logger)

    if params.eval:
        eval(agent_class, env_class, params, logger, wandb_session)
    else:
        train(agent_class, env_class, params, logger, wandb_session)

    if wandb_session:
        wandb_session.finish()

    gs.destroy()  # Clean up Genesis resources after training/eval is complete

    return params


def run_pipeline(args):
    """
    Single-command leader -> follower training pipeline (`--pipeline`).

    Trains the leader to completion (its weights/logs are stored under logs/ exactly as in a
    normal training run), then immediately trains the follower against the checkpoint the
    leader run just produced, storing the follower's own weights/logs the same way.

    This does not change the original, fully manual two-command workflow described in the
    README (train the leader, hand-edit the leader config into the follower experiment
    scripts, train the follower): that path still works unchanged whenever --pipeline is
    not passed, both from the CLI and by calling _run()/train()/eval() directly.
    """
    if not args.leader_genesis_params or not args.leader_rl_params:
        raise ValueError(
            "--pipeline requires --leader_genesis_params and --leader_rl_params "
            "(the configs used to train the leader)."
        )
    if args.eval:
        raise ValueError("--pipeline trains the leader and follower; it is not an evaluation mode. "
                          "Omit --eval (or run the follower's own eval afterwards).")

    leader_exp_name = args.leader_exp_name or f"{args.exp_name}_leader"

    # --- Step 1: train the leader, exactly as the manual "Leader Training" command would. ---
    leader_args = deepcopy(args)
    leader_args.exp_name = leader_exp_name
    leader_args.eval = False
    leader_args.continue_training = False
    leader_args.genesis_params = args.leader_genesis_params
    leader_args.rl_params = args.leader_rl_params
    leader_args.weights_dir = "none"

    print(f"{ROCKET_STR} pipeline: training leader '{leader_exp_name}' ...")
    leader_params = _run(leader_args)
    leader_weights_dir = os.path.basename(leader_params.paths.root)
    leader_checkpoint = leader_params.rl_params.total_frames
    print(f"{SUCCESS_STR} pipeline: leader done -> logs/{leader_weights_dir} (checkpoint {leader_checkpoint})")

    # --- Step 2: train the follower, pointed at the checkpoint the leader run just produced. ---
    # These leader_* fields are consumed by params.py:_attach_leader_params(), which exposes
    # them to the follower experiment scripts as params.leader (see init_rl_leader() in
    # experiment/RL_leader_and_PPO/*.py). leader_genesis_params/leader_rl_params are already
    # correct on this deepcopy -- they're the same leader configs step 1 just trained with.
    follower_args = deepcopy(args)
    follower_args.pipeline = False
    follower_args.leader_exp_name = leader_exp_name
    follower_args.leader_checkpoint = leader_checkpoint
    follower_args.leader_weights_dir = leader_weights_dir

    print(f"{ROCKET_STR} pipeline: training follower '{args.exp_name}' against leader '{leader_weights_dir}' ...")
    follower_params = _run(follower_args)
    follower_weights_dir = os.path.basename(follower_params.paths.root)
    print(f"{SUCCESS_STR} pipeline: follower done -> logs/{follower_weights_dir}")

    return follower_params


def _metrics_base_name(params):
    return f"{params.rl_params.scenario_name}_rf_{params.rl_params.algorithm}"


def _load_metrics_curve(directory, base_name):
    path = os.path.join(directory, f"MEAN_CUM_REWS_{base_name}.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Expected metrics file not found: {path}. Each seed run must complete at least one "
            f"logged evaluation instance before its curve can be aggregated."
        )
    return np.load(path)


def run_multiseed(args):
    """
    Statistical-rigor runner (`--n_seeds N`): repeats a --pipeline training run, or a standalone
    --eval run, once per seed (seed_base, seed_base+1, ..., seed_base+N-1), then aggregates the
    per-seed learning curves / final returns into a mean +/- 95% confidence-interval band.

    Each seed's own run is stored under its own logs/<...>-<exp_name>_seed<k> directory exactly as
    a normal single-seed run would be -- nothing about a single seed's outputs changes. Only the
    aggregation step is new, written to logs/<exp_name>_multiseed/.

    --n_seeds 1 (the default) skips this entirely; main() calls run_pipeline()/_run() directly, so
    single-seed behavior is byte-for-byte unchanged.
    """
    n_seeds = args.n_seeds
    # seed_base: --seed if given, else the YAML's own genesis_params.seed, read back from the
    # first seed run once it's known (see the loop below).
    seed_base = args.seed
    base_exp_name = args.exp_name
    if args.eval:
        mode_str = "evaluation"
    elif args.pipeline:
        mode_str = "pipeline (leader+follower training)"
    else:
        mode_str = "training"

    print(f"{ROCKET_STR} multiseed: running {n_seeds} seeds of {mode_str} for '{base_exp_name}' ...")

    per_seed_curves = []
    seeds_used = []
    metrics_dir = None
    base_name = None

    for i in range(n_seeds):
        seed_args = deepcopy(args)
        seed_args.n_seeds = 1  # each per-seed run is itself a normal single-seed run
        seed_args.exp_name = f"{base_exp_name}_seed{i}"

        if seed_base is not None:
            # Either --seed was given, or seed 0 already ran and told us the YAML's own seed.
            seed_args.seed = seed_base + i
        # else (only possible on i == 0): seed_args.seed stays None, so this first run falls back
        # to genesis_params.seed as-is; seed_base is read back from it right after, below, so
        # seeds 1..N-1 can offset from it.

        print(f"{ROCKET_STR} multiseed: seed run {i + 1}/{n_seeds} (exp_name='{seed_args.exp_name}') ...")

        if args.pipeline:
            seed_params = run_pipeline(seed_args)
        else:
            seed_params = _run(seed_args)

        # Training (--pipeline, or a plain training run) logs its learning curve under
        # training_metrics; a standalone --eval run logs its final-return curve under
        # evaluation_metrics. This mirrors path_map in experiment/*/train.py and eval.py.
        metrics_dir = seed_params.paths.evaluation_metrics if args.eval else seed_params.paths.training_metrics

        if seed_base is None:
            seed_base = seed_params.genesis_params.seed

        base_name = _metrics_base_name(seed_params)
        per_seed_curves.append(_load_metrics_curve(metrics_dir, base_name))
        seeds_used.append(seed_params.genesis_params.seed)

    # --- Aggregate across seeds ---
    multiseed_dir = os.path.join("logs", f"{base_exp_name}_multiseed")
    print(f"{ROCKET_STR} multiseed: aggregating {n_seeds} seeds ({seeds_used}) -> {multiseed_dir}")

    stats = save_seed_confidence_interval(multiseed_dir, base_name, per_seed_curves, seeds_used)

    if stats.n_points < max(len(c) for c in per_seed_curves):
        print(f"{WARNING_STR} multiseed: seed curves had different lengths; aggregated to the "
              f"shortest common length ({stats.n_points} points).")

    plot_seed_confidence_interval(
        multiseed_dir, base_name, stats,
        title=f"{'Evaluation' if args.eval else 'Training'} Returns "
              f"(mean ± 95% CI, n={n_seeds} seeds) - {base_exp_name}",
    )

    print(f"{SUCCESS_STR} multiseed: done. mean/CI data + plot saved under {multiseed_dir}/")


def main(args):
    if args.n_seeds > 1:
        run_multiseed(args)
    elif args.pipeline:
        run_pipeline(args)
    else:
        _run(args)


if __name__ == "__main__":
    main(parse_args())
