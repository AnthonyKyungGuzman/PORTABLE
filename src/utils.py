import logging
from logging.handlers import RotatingFileHandler
import os
from datetime import datetime
import shutil
import matplotlib
# Use the 'Agg' backend BEFORE importing pyplot
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Optional
from collections import deque
import torch
import numpy as np
import random

from types import SimpleNamespace as SN

from env.gs_utils import gs_init
from RL import AGENT_REGISTRY
from env import ENVS_REGISTRY

PROJECT_NAME = "DeTOMAR"
TRAINING_STR = "Training \U0001F3CB"
EVAL_STR = "Eval \U0001F575"
SUCCESS_STR = "\U00002705"
FIRE_STR = "\U0001F525"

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


def get_agent(params, logger):

    agent_name = params.rl_params.algorithm
    
    if agent_name not in AGENT_REGISTRY:
        logger.error(f"Algorithm {agent_name} not found in registry")
        raise ValueError(f"Unknown agent: {agent_name}")
    
    logger.info(f"Initializing: {agent_name}")

    agent = AGENT_REGISTRY[agent_name](params, logger)

    logger.info(f"Agent {agent_name} initialized successfully {SUCCESS_STR}")
    
    return agent

def get_env_class(params, logger):

    env_name = params.genesis_params.env_name
    
    if env_name not in ENVS_REGISTRY:
        logger.error(f"Environment {env_name} not found in registry")
        raise ValueError(f"Unknown environment: {env_name}")
    
    logger.info(f"Getting {env_name}")

    return AGENT_REGISTRY[env_name]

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
        log_dir = f"logs/{args.exp_name}-{datetime.now().strftime('%Y_%m_%d_%H%M%S')}"
        if os.path.exists(log_dir):
            shutil.rmtree(log_dir)
        os.makedirs(log_dir, exist_ok=True)
    
    return log_dir



def _initialize_directory_structure(log_dir):
    training_dir = log_dir + "/training" 
    training_eval_metrics_dir = training_dir + "/evaluation_metrics"

    eval_dir = log_dir + "/evaluation"
    eval_metrics_dir = eval_dir + "/metrics"

    os.makedirs(training_dir, exist_ok=True)
    os.makedirs(training_eval_metrics_dir, exist_ok=True)

    os.makedirs(eval_dir, exist_ok=True)
    os.makedirs(eval_metrics_dir, exist_ok=True)

    paths = SN(root=log_dir, 
               training=training_dir, 
               training_metrics=training_eval_metrics_dir, 
               evaluation=eval_dir,
               evaluation_metrics= eval_metrics_dir )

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
    
    mv_avg.env_return = MovingAverageReward(mv_avg_config)
    
    return mv_avg


def setup_session(env_class, params, logger, mode_str, mode):
    
    logger.info(f"{mode_str} : Creating env {mode} ...")
    env = env_class(params=params, logger=logger, mode=mode)
    
    logger.info(f"{mode_str} : Env {mode} created {SUCCESS_STR}")
    logger.info(f"{mode_str} : Env {mode} Info: {env.get_env_info()}")
    
    ma_tracker = _get_moving_average_tracker(params)
    logger.info(f"{mode_str} : Moving Average trackers initialized {SUCCESS_STR}")
    
    return env, ma_tracker


class TrajectoryRecorder:
    def __init__(self, num_envs: int, num_rovers: int, logger: logging, save_path: str, record_dims: int = 3):
        """
        Initializes the recorder.
        """
        self.num_envs = num_envs
        self.num_rovers = num_rovers
        self.record_dims = record_dims
        self.logger = logger
        self.save_path = save_path+"/recorder_data"

        os.makedirs(self.save_path, exist_ok=True)
        
        # Trajectory storage
        self._all_rover_positions_history: List[torch.Tensor] = []
        
        # Obstacle storage (static for the run)
        self._obstacle_pos: Optional[torch.Tensor] = None
        self._obstacle_radii: Optional[torch.Tensor] = None
        self.set_mesh_topology(self._generate_mesh_topology())
        
        self.logger.info(f"Trajectory Recorder initialized for {num_envs} envs, {num_rovers} rovers, {record_dims} dims.")
    
    def _get_env_output_path(self, env_idx: int, filename: str) -> str:
        """
        Creates the environment-specific directory and returns the full path for the file.
        """
        # Create the environment folder path (e.g., simulation_results/env_0/)
        env_folder = os.path.join(self.save_path, f"env_{env_idx}")
        os.makedirs(env_folder, exist_ok=True)
        
        # Return the full path to the file inside the environment folder
        return os.path.join(env_folder, filename)
    
    def _get_plots_output_path(self, env_idx: int, filename: str) -> str:
        """
        Creates the environment-specific directory and returns the full path for the file.
        """
        # Create the environment folder path (e.g., simulation_results/env_0/)
        plots_folder = os.path.join(self.save_path, f"env_{env_idx}/plots")
        os.makedirs(plots_folder, exist_ok=True)
        
        # Return the full path to the file inside the environment folder
        return os.path.join(plots_folder, filename)
    
    def _get_data_output_path(self, env_idx: int, filename: str) -> str:
        """
        Creates the environment-specific directory and returns the full path for the file.
        """
        # Create the environment folder path (e.g., simulation_results/env_0/)
        data_folder = os.path.join(self.save_path, f"env_{env_idx}/data")
        os.makedirs(data_folder, exist_ok=True)
        
        # Return the full path to the file inside the environment folder
        return os.path.join(data_folder, filename)
    

    def set_goal_position(self, goal_pos: torch.Tensor):
        """
        Stores the static goal position for all environments.
        
        Args:
            goal_pos (torch.Tensor): Goal positions. Shape: [num_envs, record_dims].
        """
        expected_shape = (self.num_envs, self.record_dims)
        if goal_pos.shape != expected_shape:
             raise ValueError(
                f"Expected goal_pos shape {expected_shape}, but got {goal_pos.shape}"
            )
        # Detach and store on CPU
        self._goal_pos = goal_pos.cpu().detach()
        # self.logger.info("Goal positions set successfully.")

    def set_obstacles(self, obstacle_pos: torch.Tensor, obstacle_radii: torch.Tensor):
        """
        Stores the static positions and radii of all obstacles.
        
        Args:
            obstacle_pos (torch.Tensor): Obstacle positions. Shape: [num_envs, num_obstacles, record_dims].
            obstacle_radii (torch.Tensor): Obstacle radii. Shape: [num_envs, num_obstacles].
        """
        if obstacle_pos.shape[0] != self.num_envs or obstacle_pos.shape[2] != self.record_dims:
             raise ValueError(
                f"Expected obstacle_pos shape to start with ({self.num_envs}, N, {self.record_dims}), "
                f"but got {obstacle_pos.shape}"
            )
        if obstacle_radii.shape[0] != self.num_envs or obstacle_radii.shape[1] != obstacle_pos.shape[1]:
            raise ValueError("obstacle_radii must have shape [num_envs, num_obstacles].")

        # Detach and store on CPU
        self._obstacle_pos = obstacle_pos.cpu().detach()
        self._obstacle_radii = obstacle_radii.cpu().detach()
        # self.logger.info(f"Obstacle data set: {obstacle_pos.shape[1]} obstacles recorded.")

    def record_step(self, current_rover_positions: torch.Tensor):
        """
        Records the current positions of all rovers for all environments.
        """
        if current_rover_positions.shape != (self.num_envs, self.num_rovers, self.record_dims):
            raise ValueError(
                f"Expected position shape {(self.num_envs, self.num_rovers, self.record_dims)}, "
                f"but got {current_rover_positions.shape}"
            )
        self._all_rover_positions_history.append(current_rover_positions.cpu().detach())

    def get_recorded_data(self) -> Optional[torch.Tensor]:
        """
        Returns all recorded trajectory data as a single tensor.
        """
        if not self._all_rover_positions_history:
            return None
        return torch.stack(self._all_rover_positions_history, dim=0)
    
    def clear_environment_data(self, env_idx: int):
        """
        Sets the trajectory data for a specific environment index to NaN 
        across all timesteps, effectively clearing it for analysis/plotting.
        
        Args:
            env_idx (int): The index of the environment to clear (0 to num_envs - 1).
        """
        if env_idx < 0 or env_idx >= self.num_envs:
            raise ValueError(f"env_idx must be between 0 and {self.num_envs - 1}")
        
        if not self._all_rover_positions_history:
            self.logger.info("History is empty. Nothing to clear.")
            return

        # Set the slice corresponding to env_idx to NaN for every tensor (timestep)
        for t in range(len(self._all_rover_positions_history)):
            self._all_rover_positions_history[t][env_idx, :, :] = torch.nan
            
        # self.logger.info(f"Trajectory data cleared for Environment {env_idx}.")
    
    def _generate_mesh_topology(self):
        topology = []
        for i in range(self.num_rovers):
            if i == self.num_rovers-1:
                a = (i,0)
            else:
                a = (i,i+1)
            topology.append(a)
        return topology

    def set_mesh_topology(self, topology: List[tuple]):
        """
        Define the topology of the mesh (which rovers are conected).
        Example: [(0, 1), (1, 2)]
        """
        for link in topology:
            if len(link) != 2 or link[0] >= self.num_rovers or link[1] >= self.num_rovers:
                 raise ValueError("Every joint should be a tuple of 2 valid indexes of the rover.")
        self._mesh_topology = topology
        # self.logger.info(f"Mesh topology stablished with {len(topology)} joints.")
    

    def plot_trajectories(
        self, 
        env_idx: int, 
        file_name: str,
        figure_title: str = "Rover Trajectories", 
        show_plot: bool = False,
        
    ) -> None:
        """
        Plots the trajectories for all rovers in a specific environment and includes obstacles.
        """
        if env_idx < 0 or env_idx >= self.num_envs:
            raise ValueError(f"env_idx must be between 0 and {self.num_envs - 1}")
        
        all_data = self.get_recorded_data()
        
        fig, ax = plt.subplots(figsize=(8, 8))

        ax.set_title(f"{figure_title} - Environment {env_idx}")

        # --- 1. Plot Obstacles (NEW) ---
        if self._obstacle_pos is not None and self._obstacle_radii is not None:
            
            obs_pos_env = self._obstacle_pos[env_idx].numpy() # [num_obstacles, record_dims]
            obs_radii_env = self._obstacle_radii[env_idx].numpy() # [num_obstacles]

            for obs_idx in range(obs_pos_env.shape[0]):
                center_x, center_y = obs_pos_env[obs_idx, 0], obs_pos_env[obs_idx, 1]
                radius = obs_radii_env[obs_idx]
                
                # Create a circle patch for the obstacle
                circle = plt.Circle(
                    (center_x, center_y), 
                    radius, 
                    color='gray', 
                    alpha=0.6, 
                    fill=True, 
                    zorder=1
                )
                ax.add_patch(circle)

        if self._goal_pos is not None:
            goal_pos_env = self._goal_pos[env_idx].numpy()
            goal_x, goal_y = goal_pos_env[0], goal_pos_env[1]
            # Goal is plotted as a distinctive marker ('P' for pentagon/star)
            ax.plot(goal_x, goal_y, 'P', color='gold', markersize=12, markeredgecolor='black', 
                    label="Goal Position", zorder=4)
        
        # --- 2. Plot Rover Trajectories ---
        if all_data is not None:
            env_data = all_data[:, env_idx, :, :]

            if self._mesh_topology is not None:
                
                mesh_data_xy = env_data[..., :2].numpy() 
                
                for i, j in self._mesh_topology:
                    
                    x_start = mesh_data_xy[:, i, 0] 
                    x_end = mesh_data_xy[:, j, 0]   
                    y_start = mesh_data_xy[:, i, 1] 
                    y_end = mesh_data_xy[:, j, 1]   
                    
                    x_segments = np.stack([x_start, x_end], axis=-1)
                    y_segments = np.stack([y_start, y_end], axis=-1)
                 
                    for t in range(len(x_segments)):
                        ax.plot(x_segments[t], y_segments[t], 
                                color='purple', 
                                alpha=0.15, # 
                                linewidth=0.5, 
                                zorder=1) 
                    
                last_pos = mesh_data_xy[-1]
                for i, j in self._mesh_topology:
                    ax.plot([last_pos[i, 0], last_pos[j, 0]], 
                            [last_pos[i, 1], last_pos[j, 1]], 
                            color='purple', 
                            linewidth=2, 
                            zorder=3, 
                            label='Mesh' if i == self._mesh_topology[0][0] and j == self._mesh_topology[0][1] else None)
            
            for rover_id in range(self.num_rovers):
                rover_trajectory = env_data[:, rover_id, :]
                
                # Plot X vs Y (zorder=2 to be above obstacles)
                ax.plot(rover_trajectory[:, 0], rover_trajectory[:, 1], 
                        label=f'Rover {rover_id + 1}', linewidth=1.5, zorder=2)
                
                # Plot start and end points
                ax.plot(rover_trajectory[0, 0], rover_trajectory[0, 1], 'go', markersize=6, zorder=3) # Start
                ax.plot(rover_trajectory[-1, 0], rover_trajectory[-1, 1], 'rx', markersize=6, zorder=3) # End
        else:
            ax.text(0.5, 0.5, "No Trajectory Data Recorded", transform=ax.transAxes, ha='center')

        ax.set_xlabel("X Position")
        ax.set_ylabel("Y Position")
        ax.legend(loc='best')
        ax.grid(True)
        ax.set_aspect('equal', adjustable='box')

        # --- Saving Plot ---
        if self.save_path:
            file_name = self._get_plots_output_path(env_idx, file_name)
            fig.savefig(file_name, bbox_inches='tight', dpi=300)
            # self.logger.info(f"Plot saved successfully to: {self.save_path}")

        if show_plot:
            plt.show()

        plt.close(fig)
        

    def save_data(self, filename: str, format: str = 'npy'):
        """Saves the recorded trajectory data to a file."""
        data_to_save = self.get_recorded_data()
        if data_to_save is None:
            self.logger.info("No data recorded to save.")
            return
 
        filename = self.save_path + "/all_data_" + filename
        if format == 'npy':   
            np.save(filename, data_to_save.numpy())
            self.logger.info(f"Trajectory data saved to {filename} (NumPy format).")
        elif format == 'pt':
            torch.save(data_to_save, filename)
            self.logger.info(f"Trajectory data saved to {filename} (PyTorch format).")
        else:
            raise ValueError(f"Unsupported save format: {format}. Choose 'npy' or 'pt'.")
    
    def save_environment_data(self, env_idx: int, filename: str, format: str = 'npy'):
        """
        Saves the recorded trajectory data ONLY for a specific environment index.

        Args:
            env_idx (int): The index of the environment to save (0 to num_envs - 1).
            filename (str): Path to save the file (e.g., "trajectories_env_0.npy").
            format (str): 'npy' for NumPy array, 'pt' for PyTorch tensor.
        """
        if env_idx < 0 or env_idx >= self.num_envs:
            raise ValueError(f"env_idx must be between 0 and {self.num_envs - 1}")

        full_data = self.get_recorded_data()
        if full_data is None:
            self.logger.info("No data recorded to save.")
            return

        # 1. Slice the data: select the specific environment index
        # Full data shape: [num_timesteps, num_envs, num_rovers, record_dims]
        # Sliced data shape: [num_timesteps, num_rovers, record_dims]
        env_data_to_save = full_data[:, env_idx, :, :]
        filename = self._get_data_output_path(env_idx, filename)
        # 2. Save the sliced tensor based on the requested format
        if format == 'npy':
            np.save(filename, env_data_to_save.numpy())
            # self.logger.info(f"Trajectory data for Environment {env_idx} saved to {filename} (NumPy format).")
        elif format == 'pt':
            torch.save(env_data_to_save, filename)
            self.logger.info(f"Trajectory data for Environment {env_idx} saved to {filename} (PyTorch format).")
        else:
            raise ValueError(f"Unsupported save format: {format}. Choose 'npy' or 'pt'.")

    def clear_data(self):
        """Clears all recorded trajectory data, preparing for a new recording."""
        self._all_rover_positions_history.clear()
        # self.logger.info("Trajectory history cleared.")


class MovingAverageReward:
    def __init__(self, window_size=100, device="cpu"):
        self.window_size = window_size
        self.rewards = deque(maxlen=window_size)
        self.device = device

    def add_reward(self, reward):
        """
        Add a new reward and update the moving average.
        """
        if not torch.is_tensor(reward):
            reward = torch.tensor(reward, dtype=torch.float32, device=self.device)
        self.rewards.append(reward)

    def get_average(self):
        """
        Get the current moving average of the stored rewards.
        """
        if not self.rewards:
            return torch.tensor(0.0, device=self.device)
        return torch.mean(torch.stack(list(self.rewards)))



# class MovingAverageReward:
#     """
#     Calculates the moving average reward for N environments simultaneously.
#     Rewards are stored as tensors of shape (N, 1) or (N,).
#     """
#     def __init__(self, num_envs: int, window_size: int = 100, device: str = "cpu"):
#         # The number of environments being tracked
#         self.num_envs = num_envs
#         self.window_size = window_size
#         self.device = device
        
#         # Stores tensors of shape (N_envs,) or (N_envs, 1)
#         # Each element in the deque is a timestep's worth of rewards for all environments.
#         self.rewards = deque(maxlen=window_size)
        
#         # Tensors to track sums for mean and variance calculation
#         self._current_sum = torch.zeros(self.num_envs, device=self.device)
#         self._current_sum_sq = torch.zeros(self.num_envs, device=self.device) 
#         self._count = 0

# # ---

#     def add_reward(self, reward: torch.Tensor):
#         """
#         Add a new reward tensor of shape (N_envs,) or (N_envs, 1) 
#         and updates the moving average.
#         """
#         if not torch.is_tensor(reward):
#             reward = torch.tensor(reward, dtype=torch.float32, device=self.device)
        
#         # Normalize shape
#         if reward.ndim > 1:
#             reward = reward.squeeze()
#         if reward.shape != (self.num_envs,):
#              raise ValueError(f"Reward shape must be ({self.num_envs},), but got {reward.shape}")
        
#         # Value to be subtracted if deque is full
#         oldest_reward = None
        
#         if len(self.rewards) == self.window_size:
#             oldest_reward = self.rewards[0]
#             # When full, popleft happens implicitly, so we must manually subtract oldest values
#             self._current_sum -= oldest_reward
#             self._current_sum_sq -= oldest_reward ** 2 # Subtract oldest squared value

#         self.rewards.append(reward)
#         self._current_sum += reward
#         self._current_sum_sq += reward ** 2 # Add the new squared value
        
#         # Only increment count until window_size is reached
#         if self._count < self.window_size:
#             self._count += 1
# # ---

#     def get_average(self) -> torch.Tensor:
#         """
#         Get the current moving average. Returns a tensor of shape (N_envs,).
#         Each element is the average reward for that specific environment.
#         """
#         if self._count == 0:
#             return torch.zeros(self.num_envs, device=self.device)
        
#         # The average is calculated by dividing the total sum by the number of timesteps.
#         return self._current_sum / self._count

# # ---

#     def get_std_dev(self) -> torch.Tensor:
#             """
#             Returns the standard deviation as a tensor of shape (N_envs,).
#             Uses Welford's algorithm principle (via variance formula) for a rolling calculation.
#             """
#             if self._count < 2:
#                 # Need at least two samples to calculate a standard deviation
#                 return torch.zeros(self.num_envs, device=self.device)
            
#             # Calculate Mean (E[X])
#             mean = self.get_average()
            
#             # Calculate Variance (Var[X] = E[X^2] - (E[X])^2)
#             # E[X^2] = sum_sq / N
#             expected_x_sq = self._current_sum_sq / self._count
            
#             # (E[X])^2 = mean^2
#             mean_sq = mean ** 2
            
#             # Variance calculation
#             variance = expected_x_sq - mean_sq
            
#             # Clamp variance at zero to prevent numerical errors leading to negative values
#             # (which can happen with floating-point arithmetic).
#             variance = torch.clamp(variance, min=0.0) 
            
#             # Standard Deviation is the square root of the Variance
#             std_dev = torch.sqrt(variance)
            
#             return std_dev

# # ---

#     def get_global_average(self) -> torch.Tensor:
#         """
#         Get the average reward across ALL environments in the window.
#         Returns a single scalar tensor.
#         """
#         if self._count == 0:
#             return torch.tensor(0.0, device=self.device)
            
#         # 1. Sum across all environments (dim=0)
#         total_sum_across_envs = torch.sum(self._current_sum)
        
#         # 2. Divide by total number of recorded values (N_envs * count)
#         total_count = self._count * self.num_envs
#         return total_sum_across_envs / total_count

#     def get_global_std_dev(self) -> torch.Tensor:
#         """
#         🆕 Returns the standard deviation across ALL recorded rewards (N_envs * window_size).
#         """
#         # Minimum count check: We need at least two rewards total for variance calculation.
#         total_count = self._count * self.num_envs
#         if total_count < 2:
#             return torch.tensor(0.0, device=self.device)
        
#         # 1. Calculate the total sums across the entire window (E * T rewards)
#         total_sum = torch.sum(self._current_sum)
#         total_sum_sq = torch.sum(self._current_sum_sq)
        
#         # 2. Calculate the Global Mean (E[X])
#         # This is the same as the result of get_global_average
#         global_mean = total_sum / total_count
        
#         # 3. Calculate Global Variance (Var[X] = E[X^2] - (E[X])^2)
        
#         # E[X^2] = total_sum_sq / total_count
#         expected_x_sq = total_sum_sq / total_count
        
#         # (E[X])^2 = global_mean^2
#         mean_sq = global_mean ** 2
        
#         global_variance = expected_x_sq - mean_sq
        
#         # 4. Standard Deviation
#         global_variance = torch.clamp(global_variance, min=0.0) 
#         global_std_dev = torch.sqrt(global_variance)
        
#         return global_std_dev