import yaml
import argparse
import os
from types import SimpleNamespace as SN
import shutil

from lib.core_utils import parse_bool
from lib.constants import TRAINING_STR,  EVAL_STR, SUCCESS_STR
from env.gs_utils import gs_display_settings

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="cloth_transport")
    parser.add_argument("-t", "--eval", action="store_true", default=False)
    parser.add_argument("-l", "--log_level",type=str, default=-1) 

    parser.add_argument("-g", "--genesis_log_level",type=str, default=-1) 
    parser.add_argument("-v", "--genesis_vis", type=parse_bool, default='default')
    parser.add_argument("-p", "--genesis_params",type=str, default="genesis_params.yaml")

    parser.add_argument("-rl", "--rl_params",type=str, default="rl_params.yaml")

    parser.add_argument("-ckpt", "--checkpoint", type=int, default=300) #checkpoint from which to load the weights
    parser.add_argument("--continue_training", action="store_true", default=False) #continue training from a specific checkpoint
    parser.add_argument("-w", "--use_wandb", type=parse_bool, default='true') # use wandb to see progress online
    parser.add_argument("--weights_dir", type=str, default="none") #directory of the experiment to load the weights from
                                                                   #to evaluate or continue training, must setup to evaluate

    # --- Leader/follower one-command pipeline. ---
    # Leaving these unset preserves the original, fully manual workflow untouched: the leader is
    # trained/evaluated by its own `main.py` call, and its config/checkpoint is hand-copied into
    # the follower experiment scripts (init_rl_leader) before a second `main.py` call trains or
    # evaluates the follower.
    #
    # --pipeline (training only): train the leader, then immediately train the follower against
    # the checkpoint the leader run just produced. --leader_genesis_params/--leader_rl_params
    # (the leader's own configs) are required; --leader_exp_name is optional.
    #
    # --eval + --leader_weights_dir (evaluation): evaluate the follower with the leader loaded
    # directly from an already-trained leader checkpoint -- no --pipeline needed, since there is
    # nothing to train. --leader_genesis_params/--leader_rl_params/--leader_checkpoint describe
    # that checkpoint; any left unset fall back to this project's leader defaults.
    parser.add_argument("--pipeline", action="store_true", default=False,
                         help="Training only: train the leader, then immediately train the follower "
                              "against the checkpoint the leader run just produced. Requires "
                              "--leader_genesis_params and --leader_rl_params; the top-level "
                              "--genesis_params/--rl_params describe the follower.")
    parser.add_argument("--leader_exp_name", type=str, default=None,
                         help="Experiment name for the leader run (--pipeline) or logging only "
                              "(--eval); the leader's logs/ dir is --leader_weights_dir either way.")
    parser.add_argument("--leader_genesis_params", type=str, default=None,
                         help="Genesis config (inside configs/) the leader was/will be trained with.")
    parser.add_argument("--leader_rl_params", type=str, default=None,
                         help="RL config (inside configs/) the leader was/will be trained with.")
    parser.add_argument("--leader_checkpoint", type=int, default=None,
                         help="[--eval] Checkpoint step number to load for the leader. "
                              "Ignored with --pipeline, which always uses the checkpoint it just produced.")
    parser.add_argument("--leader_weights_dir", type=str, default=None,
                         help="[--eval] Directory name inside logs/ containing the leader's saved "
                              "weights -- set this (with --eval) to evaluate leader+follower in one "
                              "command instead of hand-editing init_rl_leader() in the experiment scripts.")

    # --- Statistical rigor: multi-seed runs (--n_seeds) with a mean +/- confidence-interval ---
    # --- learning curve aggregated across seeds. ---
    # Leaving --n_seeds at its default of 1 preserves the original single-seed behavior exactly:
    # the seed used is whatever genesis_params.seed says in the YAML, and no aggregation step runs.
    parser.add_argument("--seed", type=int, default=None,
                         help="Overrides genesis_params.seed from the YAML for this run. With "
                              "--n_seeds > 1, main.py sets this automatically per seed run and it "
                              "should not be passed manually.")
    # --- Algorithm comparison experiments (see experiment/RL_leader_and_PPO/eval_comparison.py) ---
    # Names the output files/directory for a comparison/benchmark evaluation run so multiple
    # algorithms can be evaluated and told apart afterwards (e.g. --comparison_name PPO_square).
    # Left unset, it falls back to args.exp_name.
    parser.add_argument("--comparison_name", type=str, default=None,
                         help="Base name used to store the results of a comparison evaluation run "
                              "(experiment/RL_leader_and_PPO/eval_comparison.py). Defaults to "
                              "--exp_name when omitted.")

    parser.add_argument("--n_seeds", type=int, default=1,
                         help="Repeats the run (--pipeline, or a standalone --eval) once per seed, "
                              "using seeds seed_base, seed_base+1, ..., seed_base+n_seeds-1, where "
                              "seed_base is --seed if given, else genesis_params.seed from the YAML. "
                              "Each seed's run is stored under its own logs/ dir exactly as a normal "
                              "run would be; afterwards their learning curves (--pipeline) or final "
                              "returns (--eval) are aggregated into a mean +/- 95%% CI band, saved "
                              "under logs/<exp_name>_multiseed/.")

    return parser.parse_args()


def params_config(args, logger, paths):
    
    log_mode_str = EVAL_STR if args.eval else TRAINING_STR

    _params_to_root_dir(args, logger, paths, log_mode_str)

    logger.info(f"{log_mode_str} : Loading yaml param files - {args.genesis_params} and {args.rl_params}")
    
    params = _get_params(args, paths)
    
    logger.info(f"{log_mode_str}: Loaded yaml param files - {args.genesis_params} and {args.rl_params} {SUCCESS_STR} ")

    logger.info(f"{log_mode_str} : Env params - {vars(params.genesis_params)}")
    logger.info(f"{log_mode_str} : RL params - {vars(params.rl_params)}")

    return params


def _get_params(args, paths):

    params = SN()
    genesis_params_yaml = _read_yaml_file(args.eval, paths.root, args.genesis_params)
    rl_params_yaml = _read_yaml_file(args.eval, paths.root, args.rl_params)

    genesis_params_yaml = gs_display_settings(genesis_params_yaml, args.genesis_log_level, args.genesis_vis)

    params.genesis_params = _dict_to_sns(genesis_params_yaml['genesis']) #SN(**genesis_params_yaml['genesis'])
    params.rl_params = _dict_to_sns(rl_params_yaml['rl']) #SN(**rl_params_yaml['rl'])

    # --seed overrides the YAML's genesis_params.seed (used by --n_seeds to run the same configs
    # under different seeds without editing any YAML file). Left unset, behavior is unchanged.
    if getattr(args, 'seed', None) is not None:
        params.genesis_params.seed = args.seed

    params.seed = params.genesis_params.seed
    params.paths = paths
    params.rl_params.seed = params.genesis_params.seed

    _update_params_from_args(params, args)
    _attach_leader_params(params, args)

    return params


def _read_yaml_file(is_eval, log_dir, file_name):
    mode = "/eval/" if is_eval else "/train/"
    params_file = log_dir + "/configs/" + mode + file_name
    with open(params_file, "r") as file:
        params = yaml.safe_load(file)
    return params

def _dict_to_sns(data):
    """
    Recursively converts the dictionary to SN
    """
    if isinstance(data, dict):
        return SN(**{k: _dict_to_sns(v) for k, v in data.items()})
    else:
        return data



def _update_params_from_args(params, args):
    sync_keys = ['eval', 'checkpoint', 'continue_training', 'use_wandb', 'weights_dir']
    for key in sync_keys:
        setattr(params, key, getattr(args, key))

    params.comparison_name = getattr(args, 'comparison_name', None) or args.exp_name


def _attach_leader_params(params, args):
    """
    Optionally attaches a `params.leader` namespace describing which leader run/checkpoint
    a follower experiment script should load (see init_rl_leader() in
    experiment/RL_leader_and_PPO/*.py). Set whenever --leader_weights_dir is known, which
    happens two ways:

      - Training: `main.py --pipeline` sets it automatically once the leader run it just
        trained has finished (see main.py:run_pipeline).
      - Evaluation: pass `--eval --leader_weights_dir <dir>` directly on the command line to
        evaluate leader+follower in one command instead of hand-editing init_rl_leader() in
        the experiment scripts.

    In every other case (including the original manual two-command/two-edit workflow for both
    training and evaluation) params.leader stays None, and init_rl_leader() falls back to its
    own hardcoded defaults exactly as before.
    """
    leader_weights_dir = getattr(args, 'leader_weights_dir', None)

    if leader_weights_dir is None:
        params.leader = None
        return

    params.leader = SN(
        exp_name=getattr(args, 'leader_exp_name', None) or "cloth_transport_leader_ppo",
        genesis_params=getattr(args, 'leader_genesis_params', None) or "cloth_transport_genesis_params.yaml",
        rl_params=getattr(args, 'leader_rl_params', None) or "cloth_transport_rl_ppo_continuous_params.yaml",
        checkpoint=getattr(args, 'leader_checkpoint', None) or 100,
        weights_dir=leader_weights_dir,
    )



def _params_to_root_dir(args, logger, paths, log_mode_str):
    #Copy the params from the configs file to the current log_directory and loads the parameters from that directory
    if not args.eval and not args.continue_training:
        logger.info(f"{log_mode_str} : Copying params to experiment directory - {paths.root} ")

        experiment_params_dir = paths.root + "/configs"
        experiment_params_train_dir = experiment_params_dir + "/train/"
        experiment_params_eval_dir = experiment_params_dir + "/eval/"

        os.makedirs(experiment_params_dir, exist_ok=True)
        os.makedirs(experiment_params_train_dir, exist_ok=True)
        os.makedirs(experiment_params_eval_dir, exist_ok=True)

        genesis_params_file = "configs/" + args.genesis_params 
        rl_params_file = "configs/" + args.rl_params

        shutil.copy(genesis_params_file, experiment_params_train_dir)
        shutil.copy(rl_params_file, experiment_params_train_dir)

        shutil.copy(genesis_params_file, experiment_params_eval_dir)
        shutil.copy(rl_params_file, experiment_params_eval_dir)

        logger.info(f"{log_mode_str} : Params to experiment directory copied {SUCCESS_STR}")
