from lib.trackers import TrajectoryRecorder

import logging
import torch

def test_trajectory_recorder():
    logger =logging.getLogger()
    path = "logs/cloth_transport-2025_12_23_031145"+"/training"

    traj_recorder = TrajectoryRecorder(num_rovers=4,logger=logger, save_path=path, record_dims=2)
    
    goal_pos = torch.tensor([3,3],dtype=torch.float).unsqueeze(0)
    # obs_radii = ((torch.rand(size=(5,1),dtype=torch.float)+1)*2).unsqueeze(0)
    # obs_pos = ((torch.rand(size=(5,2),dtype=torch.float) -0.5) * 2).unsqueeze(0)
    # print(goal_pos)
    # print(goal_pos.shape)
    # print(obs_radii)
    # print(obs_radii.shape)
    # print(obs_pos)
    # print(obs_pos.shape)
    traj_recorder.clear_data()
    traj_recorder.set_goal_position(goal_pos)
    # traj_recorder.set_obstacles(obstacle_pos=obs_pos, obstacle_radii=obs_radii)

    for i in range(11):
        rovers_pos= ((torch.rand(size=(4,2),dtype=torch.float) -0.5) * 4).unsqueeze(0)
        traj_recorder.record_step(current_rover_positions=rovers_pos)
    
    traj_recorder.plot_trajectories(figure_title="Test_Plot",
                                    file_name="tes_plot",
                                    show_plot=False)
    
    traj_recorder.save_data(filename="rover_pos")






if __name__ == "__main__":
    test_trajectory_recorder()
    



