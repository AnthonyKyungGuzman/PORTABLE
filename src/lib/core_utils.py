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

