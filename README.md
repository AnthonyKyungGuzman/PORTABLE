# DeTOMAR
Deformation and Transport of Deformable Objects via Physics-Informed Port-Hamiltonian Multi-Agent Reinforcement Learning


# TODO:
TEST:
 * Clock class
 * Trajectory tracker class
 - RL algorithm
 - Environment

Trajectory tracker:
 * Remove from many environments

RL_ALGORITHMS:
 - Refactor all config
 - Improve logic in continue training (for buffer, random actions)
 - Remove frame counter from algorithm
 - Add function:
    - get_nets that returns the nets in a list so they can be debuged in wandb
    - to_device for every net
    - returning the losses in a dictionary only value not tensor
    
SIMULATION:
 - Generate returns in SN 
 - Add configure mode
 - Improve logic to enable and disable obstacles
 - See how to detect collisions with genesis
 - Use a simpler rover (omnidirectional) - less joints faster simulation
 - Return type in step function change from dict to SN

UTILS:
 - Create function that plots the returns from the numpy file (create it so it can be called in experiment of after experiment)
 