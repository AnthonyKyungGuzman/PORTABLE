import logging
from logging.handlers import RotatingFileHandler
import os
from datetime import datetime
import shutil
import torch
import numpy as np
import random
from types import SimpleNamespace as SN
import matplotlib.pyplot as plt
import seaborn as sns

from env.gs_utils import gs_init
from lib.trackers import MovingAverageReward, Clock
from lib.constants import SUCCESS_STR



def parse_bool(s):
    return {'true': True, 'false': False, 'default':-1 }[s.lower()]

def initialize_system(args):
    log_dir = _get_log_dir(args)
    paths = _initialize_directory_structure(log_dir)

    log_file_dir = paths.evaluation if args.eval else paths.training

    log_file_name = log_file_dir + f"/{datetime.now().strftime('%Y_%m_%d_%H%M%S')}.log"

    logger = _setup_logger(args.exp_name, log_file_name, max_bytes=500_000_000, backup_count=10, log_level=args.log_level)

    return logger, paths

def system_config(params, logger):
    _set_random_seeds(params.seed, logger)
    params.device = gs_init(params.genesis_params)


def _setup_logger(exp_name="experiment", logFileName="log", max_bytes=5_000_000, backup_count=3, log_level='INFO'):
    """
    Sets up a logger that writes both to console and to a rotating file.
    
    Args:
        exp_name (str): Experiment name used for the log file name.
        logFileName (str): Full path to the file name + file name
        max_bytes (int): Max size per log file before rotation (default 5MB).
        backup_count (int): Number of backup log files to keep.
    """
    # Ensure logs folder exists
    os.makedirs("logs", exist_ok=True)
    
    # Log file with timestamp
    log_filename = f"{logFileName}"
    
    # Create the rotating file handler
    file_handler = RotatingFileHandler(
        log_filename, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
    )
    
    # Set up console handler
    console_handler = logging.StreamHandler()
    
    # Common formatter
    formatter = logging.Formatter("[%(asctime)s | %(levelname)-4s | %(name)s ] %(message)s")
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Get logger
    logger = logging.getLogger(exp_name)
    logger.setLevel(log_level)
    
    # Avoid duplicate handlers if setup_logger() is called multiple times
    if not logger.handlers:
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
    
    return logger


def _get_log_dir(args):
    log_dir = ""

    if args.eval or args.continue_training:
        log_dir = f"logs/" + args.weights_dir
    else:
        log_dir = f"logs/{datetime.now().strftime('%Y_%m_%d_%H%M%S')}-{args.exp_name}"
        if os.path.exists(log_dir):
            shutil.rmtree(log_dir)
        os.makedirs(log_dir, exist_ok=True)
    
    return log_dir



def _initialize_directory_structure(log_dir):
    training_dir = log_dir + "/training" 
    training_eval_metrics_dir = training_dir + "/evaluation_metrics"

    eval_dir = log_dir + "/evaluation"
    eval_metrics_dir = eval_dir + "/metrics"

    rl_algorithm_dir = log_dir + "/rl_algorithm"

    os.makedirs(training_dir, exist_ok=True)
    os.makedirs(training_eval_metrics_dir, exist_ok=True)

    os.makedirs(eval_dir, exist_ok=True)
    os.makedirs(eval_metrics_dir, exist_ok=True)

    os.makedirs(rl_algorithm_dir, exist_ok=True)

    paths = SN(root=log_dir, 
               training=training_dir, 
               training_metrics=training_eval_metrics_dir, 
               evaluation=eval_dir,
               evaluation_metrics= eval_metrics_dir,
               rl_algorithm = rl_algorithm_dir )

    return paths


def _set_random_seeds(seed: int, logger: logging.Logger) -> None:
    """
    Sets the global seed for all libraries to ensure experimental reproducibility.
    
    Args:
        seed (int): The numerical seed to be applied across all engines.
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    np.random.seed(seed)
    
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed) # For multi-GPU setups
        
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    logger.info(f"Reproducibility protocol established with seed: {seed}")


def _get_moving_average_tracker(params):

    mv_avg = SN()
    mv_avg_config = {"window_size": 100, "device": params.device}
    for reward_type in params.rl_params.reward.type:
        setattr(mv_avg, reward_type, MovingAverageReward(**mv_avg_config))
    
    mv_avg.env_return = MovingAverageReward(**mv_avg_config)
    
    return mv_avg

def setup_session(env_class, params, logger, mode_str, mode):
    
    logger.info(f"{mode_str} : Creating env {mode} ...")
    env = env_class(params=params, logger=logger, mode=mode)
    
    logger.info(f"{mode_str} : Env {mode} created {SUCCESS_STR}")
    logger.info(f"{mode_str} : Env {mode} Info: {env.get_env_info()}")
    
    ma_tracker = _get_moving_average_tracker(params)
    logger.info(f"{mode_str} : Moving Average trackers initialized {SUCCESS_STR}")
    
    return env, ma_tracker

def get_clock(params, logger, mode='train'):
    
    logger.info(f"Creating clock to keep count of episodes and frames ...")

    match mode:
        case 'train':
            clock_max_frame = params.rl_params.total_frames
            max_e = None 
        case 'eval' | _:     
            clock_max_frame = params.rl_params.max_steps_per_episode_eval #max frames in evaluation mode
            max_e = params.rl_params.num_test_episodes         
    
    clock = Clock(max_frame=clock_max_frame)

    if max_e:
        clock.set('max_episodes',max_e)
    
    if params.continue_training:
        clock.load(params.checkpoint)
        if max_e:
            clock.set('instance',max_e)   #TODO: Fix this in case more than one time the training is continued.
        logger.info(f"Clock state restored from: {params.checkpoint}")
    
    logger.info(f"Clock created {SUCCESS_STR}")
    return clock



def update_ma_tracker(params, ma_tracker, extras):

    for reward_type in params.rl_params.reward.type:
        reward_tracker = getattr(ma_tracker, reward_type)
        reward_value = getattr(extras.episode, reward_type)
        reward_tracker.add_reward(reward_value)
    
    ma_tracker.env_return.add_reward(extras.episode.env_return)


def get_ma_tracker_avg(params, ma_tracker):

    ma_suffix_str = "_return_ma"
    returns = {
        f"{reward_type}{ma_suffix_str}": getattr(ma_tracker, reward_type).get_average()
        for reward_type in params.rl_params.reward.type
    }

    returns["env_return_ma"] = ma_tracker.env_return.get_average()
    
    return returns
  
def get_sim_returns(params, extras):
    
    return_suffix_str = "_return"
    returns = {
        f"{reward_type}{return_suffix_str}": getattr(extras.episode, reward_type)
        for reward_type in params.rl_params.reward.type
    }

    returns["env_return"] = extras.episode.env_return
    
    return returns


def append_to_numpy(directory, filename, data):

    os.makedirs(directory, exist_ok=True)
    filepath = os.path.join(directory, f"{filename}.npy")
    
    data_to_append = np.atleast_1d(data)
    
    if os.path.exists(filepath):
        existing_data = np.load(filepath)
        updated_data = np.concatenate((existing_data, data_to_append))
        np.save(filepath, updated_data)
    else:
        np.save(filepath, data_to_append)


def plot_numpy_file(directory, filename, title="Returns"):

    file_path = os.path.join(directory, f"{filename}.npy")
    data = np.load(file_path)

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))

    indices = np.arange(len(data))

    plt.plot(indices, data, linewidth=2, label="Return mean", color='#1f77b4')

    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel("Evaluation Instance", fontsize=12)
    plt.ylabel("Return", fontsize=12)
    plt.legend()

    image_path = os.path.splitext(file_path)[0] + ".png"
    plt.savefig(image_path, dpi=300, bbox_inches='tight')
    plt.close()


# --- Statistical rigor across seeds: aggregates N single-seed learning curves (or N single-seed
# final returns) into a mean +/- 95% confidence-interval band. Used by main.py's --n_seeds runner;
# a single-seed run never calls this, so it changes nothing about the existing per-seed outputs.

# Two-sided 95% critical values for Student's t distribution, indexed by degrees of freedom
# (n_seeds - 1). Small-N CIs need the t distribution, not the normal approximation, to not be
# overconfident; falls back to the normal approximation (1.96) once df is large enough that the
# two are indistinguishable to 2 decimal places. Avoids adding scipy as a dependency for one table.
_T95_CRITICAL_VALUES = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def _t95_critical_value(n_samples: int) -> float:
    if n_samples < 2:
        return float('nan')  # a CI needs at least 2 samples
    df = n_samples - 1
    return _T95_CRITICAL_VALUES.get(df, 1.960)  # 1.960 = normal approx, accurate for df > 30


def compute_seed_confidence_interval(curves: list) -> SN:
    """
    Aggregates one learning curve (or one scalar, wrapped as a length-1 array) per seed into a
    per-index mean, standard deviation, and 95% confidence interval half-width, using Student's t
    distribution (correct for the small seed counts typical here, e.g. n_seeds=5).

    Args:
        curves: list of 1D arrays, one per seed. Curves may differ in length (e.g. if training was
            interrupted for one seed); they are truncated to the shortest common length so every
            index in the result is backed by all n_seeds runs.

    Returns:
        SN(mean, std, ci_half_width, ci_low, ci_high, n_seeds, n_points) -- all arrays except
        n_seeds/n_points are 1D of length n_points. ci_low/ci_high = mean -/+ ci_half_width.
    """
    n_seeds = len(curves)
    if n_seeds == 0:
        raise ValueError("compute_seed_confidence_interval: no curves given")

    min_len = min(len(c) for c in curves)
    stacked = np.stack([np.asarray(c)[:min_len] for c in curves], axis=0)  # [n_seeds, n_points]

    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0, ddof=1) if n_seeds > 1 else np.zeros_like(mean)
    standard_error = std / np.sqrt(n_seeds) if n_seeds > 1 else np.zeros_like(mean)
    ci_half_width = _t95_critical_value(n_seeds) * standard_error

    return SN(
        mean=mean,
        std=std,
        ci_half_width=ci_half_width,
        ci_low=mean - ci_half_width,
        ci_high=mean + ci_half_width,
        n_seeds=n_seeds,
        n_points=min_len,
    )


def save_seed_confidence_interval(directory, filename, curves: list, seeds: list) -> SN:
    """
    Computes compute_seed_confidence_interval(curves) and saves it to `directory`:
      - <filename>_per_seed.npy   : [n_seeds, n_points] raw curves (truncated to common length)
      - <filename>_mean.npy       : [n_points] mean across seeds
      - <filename>_ci95_half.npy  : [n_points] 95% CI half-width across seeds
      - <filename>_seeds.npy      : [n_seeds] the seed values, in the same order as the rows above

    Returns the same SN that compute_seed_confidence_interval() returns.
    """
    os.makedirs(directory, exist_ok=True)
    stats = compute_seed_confidence_interval(curves)

    stacked = np.stack([np.asarray(c)[:stats.n_points] for c in curves], axis=0)
    np.save(os.path.join(directory, f"{filename}_per_seed.npy"), stacked)
    np.save(os.path.join(directory, f"{filename}_mean.npy"), stats.mean)
    np.save(os.path.join(directory, f"{filename}_ci95_half.npy"), stats.ci_half_width)
    np.save(os.path.join(directory, f"{filename}_seeds.npy"), np.asarray(seeds))

    return stats


def plot_seed_confidence_interval(directory, filename, stats: SN, title="Returns", xlabel="Evaluation Instance"):
    """
    Plots the mean curve from compute_/save_seed_confidence_interval() with a shaded 95% CI band
    across seeds, in the same visual style as plot_numpy_file(). Saved as <filename>.png.
    """
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))

    indices = np.arange(stats.n_points)

    plt.plot(indices, stats.mean, linewidth=2, label=f"Mean (n={stats.n_seeds} seeds)", color='#1f77b4')
    plt.fill_between(indices, stats.ci_low, stats.ci_high, color='#1f77b4', alpha=0.2, label="95% CI")

    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel("Return", fontsize=12)
    plt.legend()

    image_path = os.path.join(directory, f"{filename}.png")
    plt.savefig(image_path, dpi=300, bbox_inches='tight')
    plt.close()

