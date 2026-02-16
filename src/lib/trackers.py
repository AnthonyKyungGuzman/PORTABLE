#MovingAverage libraries
from collections import deque
import torch
#TrajectoryRecorder libraries
import logging
import os
import matplotlib
import numpy as np
# Use the 'Agg' backend BEFORE importing pyplot
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import List, Optional
import time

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
    

class Clock:
    '''Clock class for each env and space to keep track of relative time. Ticking and control loop is such that reset is at t=0 and epi=0'''
    '''Class obtained form https://github.com/kengz/SLM-Lab/blob/master/slm_lab/env/base.py'''
    def __init__(self, max_frame=int(1e7), clock_speed=1):
        self.max_frame = max_frame
        self.clock_speed = int(clock_speed)
        self.max_episodes = 0
        self.instance = 0
        self.reset()

    def reset(self, unit = None):
        self.t = 0
        self.frame = 0  # i.e. total_t
        self.epi = 0
        self.start_wall_t = time.time()
        self.wall_t = 0
        self.batch_size = 1  # multiplier to accurately count opt steps
        self.opt_step = 0  # count the number of optimizer updates
        if unit == 'instance':
            self.instance = 0

    def load(self, ckpt):
        '''Load clock from the checkpoint'''
        self.t = ckpt
        self.frame = ckpt
    
    def set(self, unit='max_episodes', val=0):
        setattr(self, unit, val)

    def get(self, unit='frame'):
        return getattr(self, unit)

    def get_elapsed_wall_t(self):
        '''Calculate the elapsed wall time (int seconds) since self.start_wall_t'''
        return int(time.time() - self.start_wall_t)

    def set_batch_size(self, batch_size):
        self.batch_size = batch_size

    def tick(self, unit='t'):
        if unit == 't':  # timestep
            self.t += self.clock_speed
            self.frame += self.clock_speed
            self.wall_t = self.get_elapsed_wall_t()
        elif unit == 'epi':  # episode, reset timestep
            self.epi += 1
            self.t = 0
            self.frame = 0
        elif unit == 'opt_step':
            self.opt_step += self.batch_size
        elif unit == 'instance':
            self.instance += 1 
        else:
            raise KeyError


class TrajectoryRecorder:
    def __init__(self, num_rovers: int, logger: logging, save_path: str, record_dims: int = 3):
        """
        Initializes the recorder.
        """
        self.num_envs = 1 #For shape check purposes
        self.num_rovers = num_rovers
        self.record_dims = record_dims
        self.logger = logger
        self.save_path = save_path+"/trajectories"

        os.makedirs(self.save_path, exist_ok=True)
        
        # Trajectory storage
        self._all_rover_positions_history: List[torch.Tensor] = []
        self._goal_pos: List[torch.Tensor] = []
        
        # Obstacle storage (static for the run)
        self._obstacle_pos: Optional[torch.Tensor] = None
        self._obstacle_radii: Optional[torch.Tensor] = None
        self.set_mesh_topology(self._generate_mesh_topology())
        
        self.logger.info(f"Trajectory Recorder initialized for {num_rovers} rovers, {record_dims} dims.")
    
    def _get_output_path(self, filename: str) -> str:
        """
        Creates the specific directory and returns the full path for the file.
        """
        os.makedirs(self.save_path, exist_ok=True)
        
        # Return the full path to the file inside the folder
        return os.path.join(self.save_path, filename)
    
    def _get_plots_output_path(self, filename: str) -> str:
        """
        Creates the specific directory and returns the full path for the file.
        """
        plots_folder = os.path.join(self.save_path, f"plots")
        os.makedirs(plots_folder, exist_ok=True)
        
        # Return the full path to the file inside the folder
        return os.path.join(plots_folder, filename)
    
    def _get_data_output_path(self, filename: str) -> str:
        """
        Creates the specific directory and returns the full path for the file.
        """
        data_folder = os.path.join(self.save_path, f"data")
        os.makedirs(data_folder, exist_ok=True)
        
        # Return the full path to the file inside the folder
        return os.path.join(data_folder, filename)
    

    def set_goal_position(self, goal_pos: torch.Tensor):
        """
        Stores the static goal position
        
        Args:
            goal_pos (torch.Tensor): Goal positions. Shape: [1, record_dims].
        """
        expected_shape = (self.num_envs, self.record_dims)
        if goal_pos.shape != expected_shape:
             raise ValueError(
                f"Expected goal_pos shape {expected_shape}, but got {goal_pos.shape}"
            )
        # Detach and store on CPU
        # self._goal_pos = goal_pos.cpu().detach()
        self._goal_pos.append(goal_pos.cpu().detach())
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

    def record_step(self, current_rover_positions: torch.Tensor, goal_pos: Optional[torch.Tensor] = None):
        """
        Records the current positions of all rovers for all environments.
        """
        if current_rover_positions.shape != (self.num_envs, self.num_rovers, self.record_dims):
            raise ValueError(
                f"Expected position shape {(self.num_envs, self.num_rovers, self.record_dims)}, "
                f"but got {current_rover_positions.shape}"
            )
        self._all_rover_positions_history.append(current_rover_positions.cpu().detach())
        if goal_pos is not None:
            self._goal_pos.append(goal_pos.cpu().detach())

    def get_recorded_data(self) -> Optional[torch.Tensor]:
        """
        Returns all recorded trajectory data as a single tensor.
        """
        if not self._all_rover_positions_history:
            return None
        if len(self._goal_pos)> 1:
            goal_pos = torch.stack(self._goal_pos, dim=0)
        else:
            goal_pos = self._goal_pos[0]
        return torch.stack(self._all_rover_positions_history, dim=0), goal_pos
    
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
        file_name: str,
        figure_title: str = "Rover Trajectories", 
        show_plot: bool = False,
        
    ) -> None:
        """
        Plots the trajectories for all rovers in a specific environment and includes obstacles.
        """
        
        all_data, goal_data = self.get_recorded_data()
        
        fig, ax = plt.subplots(figsize=(8, 8))

        ax.set_title(f"{figure_title}")

        # --- 1. Plot Obstacles (NEW) ---
        if self._obstacle_pos is not None and self._obstacle_radii is not None:
            
            obs_pos_env = self._obstacle_pos[0].numpy() # [num_obstacles, record_dims]
            obs_radii_env = self._obstacle_radii[0].numpy() # [num_obstacles]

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
            if len(self._goal_pos) > 1:
                goal_data_env = goal_data[:,0,:]
                ax.plot(goal_data_env[:, 0], goal_data_env[:, 1], 'P', color='gold', markersize=12, markeredgecolor='black', 
                        label="Goal Position", zorder=4)

                # Plot start and end points
                ax.plot(goal_data_env[0, 0], goal_data_env[0, 1], 'P', color='black', markersize=12, markeredgecolor='black', label="Init Goal Position", zorder=4) # Start
                ax.plot(goal_data_env[-1, 0], goal_data_env[-1, 1], 'P', color='white', markersize=12, markeredgecolor='black', label="Final Goal Position", zorder=4) # End
            else:
                goal_pos_env = self._goal_pos[0].numpy()
                goal_x, goal_y = goal_pos_env[0], goal_pos_env[1]
                # Goal is plotted as a distinctive marker ('P' for pentagon/star)
                ax.plot(goal_x, goal_y, 'P', color='gold', markersize=12, markeredgecolor='black', 
                        label="Goal Position", zorder=4)


        # --- 2. Plot Rover Trajectories ---
        if all_data is not None:
            env_data = all_data[:, 0, :, :]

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
            file_name = self._get_plots_output_path(file_name)
            fig.savefig(file_name, bbox_inches='tight', dpi=300)
            # self.logger.info(f"Plot saved successfully to: {self.save_path}")

        if show_plot:
            plt.show()

        plt.close(fig)
        

    def save_data(self, filename: str, format: str = 'npy'):
        """Saves the recorded trajectory data to a file."""
        data_to_save = list(self.get_recorded_data())

        if data_to_save is None:
            self.logger.info("No data recorded to save.")
            return

        filename = self._get_data_output_path(filename)
        if format == 'npy':   
            np.save(filename + "_trajectory.npy", data_to_save[0].numpy())  # Save trajectory
            np.save(filename + "_goal_pos.npy", data_to_save[1].numpy())  # Save goal positions as NumPy array with object dtype to handle variable-length lists
            self.logger.info(f"Trajectory data saved to {filename} (NumPy format).")
        elif format == 'pt':
            torch.save(data_to_save, filename)
            self.logger.info(f"Trajectory data saved to {filename} (PyTorch format).")
        else:
            raise ValueError(f"Unsupported save format: {format}. Choose 'npy' or 'pt'.")
    
    def clear_data(self):
        """Clears all recorded trajectory data, preparing for a new recording."""
        self._all_rover_positions_history.clear()
        self._goal_pos.clear()
        # self.logger.info("Trajectory history cleared.")




