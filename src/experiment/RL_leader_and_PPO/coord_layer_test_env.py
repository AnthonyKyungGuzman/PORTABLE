"""
Multi-Robot Leader-Follower Coordination with PyTorch
======================================================
State vector x (13 states):
  [0]   vel_x          - linear velocity x
  [1]   vel_y          - linear velocity y
  [2]   vel_w          - angular velocity
  [3]   goal_dist      - distance to goal
  [4]   goal_angle     - angle to goal
  [5]   neighbor_dist  - distance to neighbor
  [6]   neighbor_angle - angle to neighbor
  [7]   neighbor_det   - neighbor detected (0/1)
  [8]   obs_dist       - obstacle distance
  [9]   obs_angle      - obstacle angle
  [10]  obs_det        - obstacle detected (0/1)
  [11]  fc_dist        - formation center distance
  [12]  fc_angle       - formation center angle

Leader:  states [5,6,7] (neighbor) and [11,12] (fc) are always 0
Follower: states [3,4] (goal) are always 0
"""

import torch
from dataclasses import dataclass
from typing import Tuple
from env.gs_base_env import GS_BaseEnv
from enum import Enum

# ── State indices ────────────────────────────────────────────────────────────
IDX_VEL_X         = 0
IDX_VEL_Y         = 1
IDX_VEL_W         = 2
IDX_GOAL_DIST     = 3
IDX_GOAL_ANGLE    = 4
IDX_NEIGH_DIST    = 5
IDX_NEIGH_ANGLE   = 6
IDX_NEIGH_DET     = 7
IDX_OBS_DIST      = 8
IDX_OBS_ANGLE     = 9
IDX_OBS_DET       = 10
IDX_FC_DIST       = 11
IDX_FC_ANGLE      = 12

STATE_DIM = 13

# ── Action indices ────────────────────────────────────────────────────────────
IDX_LINEAR_VEL        = 0
IDX_ANGULAR_VEL       = 1

ACTION_DIM = 2


class States(Enum):
    IDX_VEL_X         = 0
    IDX_VEL_Y         = 1
    IDX_VEL_W         = 2
    IDX_GOAL_DIST     = 3
    IDX_GOAL_ANGLE    = 4
    IDX_NEIGH_DIST    = 5
    IDX_NEIGH_ANGLE   = 6
    IDX_NEIGH_DET     = 7
    IDX_OBS_DIST      = 8
    IDX_OBS_ANGLE     = 9
    IDX_OBS_DET       = 10
    IDX_FC_DIST       = 11
    IDX_FC_ANGLE      = 12

    STATE_DIM = 13



@dataclass
class CoordinationConfig:
    """Tunable hyperparameters for the coordination policy."""
    delta_w: float = 0.001          # angular velocity threshold for obstacle avoidance
    max_linear_vel: float = 1.0    # clamp ceiling  [0, 1]
    reduced_linear_vel: float = -0.5 # velocity when formation distance is exceeded, given that it will later be restricted to values between 0 and 1
    consensus_weight: float = 0.0  # α  in  w_out = α·w_agent + (1-α)·w_leader
    vel_x_index: int = IDX_VEL_X
    vel_w_index: int = IDX_VEL_W
    formation_violated: bool = False
    max_step_wait: int = 10 
    step_wait: int = 0
    max_distance: float = 0.2
    is_max_rover_distance_set: bool = False


    def set_initial_distances(self, distances):
        self.initial_distances = distances

    def set_robot_types(self, robot_types):
        self.robot_types = robot_types
    
    def set_process_formation_states_func(self, process_formation_states_func):
        self.process_formation_states_func = process_formation_states_func
    
    def set_leader_agent(self, leader_agent):
        self.leader_agent = leader_agent
    
    def set_follower_agent(self, follower_agent):
        self.follower_agent = follower_agent

    def set_params(self, params):
        self.params = params
    
    def wait_formation(self):
        waiting = False

        if self.step_wait == self.max_step_wait:
            self.step_wait = 0
            self.formation_violated = False
            
        if self.formation_violated:
            self.step_wait += 1
            waiting = True

        return waiting

    def set_formation_violated_flag(self, formation_violated):

        if self.formation_violated:
            return
        
        self.formation_violated = formation_violated

    def get_formation_flag(self):

        return self.formation_violated

    def unset_formation_violated_flag(self, formation_restored):

        if formation_restored:
            self.formation_violated = False
            self.is_max_rover_distance_set = False

        
    def set_rover_with_max_distance(self, max_distance_rover):

        if self.formation_violated:
            if not self.is_max_rover_distance_set:
                self.max_rover_distance_idx = max_distance_rover
                self.is_max_rover_distance_set = True
        
    def is_formation_restored(self, curr_distances, init_distances):
        formation_restored = False

        if self.formation_violated and self.is_max_rover_distance_set:
            diff = torch.abs(curr_distances[0][self.max_rover_distance_idx] - init_distances[0][self.max_rover_distance_idx])
            formation_restored = (curr_distances[0][self.max_rover_distance_idx] < init_distances[0][self.max_rover_distance_idx]) & (diff>= self.max_distance)
            
        return formation_restored


# =============================================================================
# RULE 1 — Formation maintenance
# =============================================================================
def apply_formation_rule(
    actions:            torch.Tensor,   # (N, 2)
    current_distances: torch.Tensor,   # (N, N)  diagonal = inf
    config:            CoordinationConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Rule 1: If any pairwise distance has grown beyond its initial value,
    clamp that robot's linear velocity to `reduced_linear_vel`.

    Parameters
    ----------
    states             : (N, 13) current state tensor
    current_distances  : (N, N)  live pairwise distances           (diag = inf)
    config             : CoordinationConfig

    Returns
    -------
    states_out         : (N, 13) updated states
    formation_violated : (N,)    bool mask — True where rule was triggered
    """
    actions_out = actions.clone()

    # # (N,) — True for every robot whose distance to at least one peer has grown
    # formation_violated = (current_distances > config.initial_distances).any(dim=1)

    # linear_vel = actions_out[:, IDX_LINEAR_VEL]
    # actions_out[:, IDX_LINEAR_VEL] = torch.where(
    #     formation_violated,
    #     torch.clamp(linear_vel, max=config.reduced_linear_vel),
    #     linear_vel,
    # )

    leader_mask  = (config.robot_types == 0)
    follower_mask= (config.robot_types == 1)
    follower_idx = follower_mask.nonzero(as_tuple=True)[0]
    leader_idx   = leader_mask.nonzero(as_tuple=True)[0]

    formation_violated = (current_distances[0][leader_idx] > config.initial_distances[leader_idx]).any(dim=1)

    linear_vel = actions_out[leader_idx, IDX_LINEAR_VEL]
    actions_out[leader_idx, IDX_LINEAR_VEL] = torch.where(
        formation_violated,
        torch.clamp(linear_vel, max=config.reduced_linear_vel),
        linear_vel,
    )

    actions_out[leader_idx, IDX_LINEAR_VEL] = -0.75
    actions_out[leader_idx, IDX_ANGULAR_VEL] = torch.sign(actions_out[leader_idx, IDX_ANGULAR_VEL])*0.125



    # close_idx = (current_distances[0][leader_idx][0] < 0.55)

    # actions_out[close_idx, IDX_LINEAR_VEL] = -0.75
    # actions_out[close_idx, IDX_ANGULAR_VEL] = torch.sign(actions_out[close_idx, IDX_ANGULAR_VEL])*0.125

    distance_norm = (current_distances[0][leader_idx]/config.initial_distances[leader_idx])

    if (distance_norm > 1).any():
        actions_out[leader_idx, IDX_LINEAR_VEL] = -1
        actions_out[leader_idx, IDX_ANGULAR_VEL] = 0.0

    return actions_out, formation_violated


def apply_formation_rule2(
    actions:            torch.Tensor,   # (N, 2)
    current_distances: torch.Tensor,   # (N, N)  diagonal = inf
    config:            CoordinationConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Rule 1: If any pairwise distance has grown beyond its initial value,
    clamp that robot's linear velocity to `reduced_linear_vel`.

    Parameters
    ----------
    states             : (N, 13) current state tensor
    current_distances  : (N, N)  live pairwise distances           (diag = inf)
    config             : CoordinationConfig

    Returns
    -------
    states_out         : (N, 13) updated states
    formation_violated : (N,)    bool mask — True where rule was triggered
    """
    actions_out = actions.clone()

    # # (N,) — True for every robot whose distance to at least one peer has grown
    # formation_violated = (current_distances > config.initial_distances).any(dim=1)

    # linear_vel = actions_out[:, IDX_LINEAR_VEL]
    # actions_out[:, IDX_LINEAR_VEL] = torch.where(
    #     formation_violated,
    #     torch.clamp(linear_vel, max=config.reduced_linear_vel),
    #     linear_vel,
    # )

    leader_mask  = (config.robot_types == 0)
    leader_idx   = leader_mask.nonzero(as_tuple=True)[0]

    actions_out[leader_idx, IDX_LINEAR_VEL] = torch.clamp(actions_out[leader_idx, IDX_LINEAR_VEL], max=-0.5)
    actions_out[leader_idx, IDX_ANGULAR_VEL] = torch.clamp(actions_out[leader_idx, IDX_ANGULAR_VEL], min=-0.25,max=0.25)


    # actions_out[leader_idx, IDX_LINEAR_VEL] = actions_out[leader_idx, IDX_LINEAR_VEL]/2
    # actions_out[leader_idx, IDX_ANGULAR_VEL] = actions_out[leader_idx, IDX_ANGULAR_VEL]/2


    formation_violated = (current_distances[0][leader_idx] > config.initial_distances[leader_idx]).any(dim=1)
    # distance_norm = (current_distances[0][leader_idx]/config.initial_distances[leader_idx])
    diff_distances = torch.abs(current_distances[0][leader_idx] - config.initial_distances[leader_idx])
    diff_distance = (diff_distances > config.max_distance).any(dim=-1)

    config.set_formation_violated_flag(formation_violated | diff_distance)
    waiting = config.wait_formation()

    if waiting:
        actions_out[leader_idx, IDX_LINEAR_VEL] = -1
        actions_out[leader_idx, IDX_ANGULAR_VEL] = 0.0



    # current_distances[0][leader_idx] > config.initial_distances[leader_idx]

    return actions_out, formation_violated

def apply_formation_rule3(
    actions:            torch.Tensor,   # (N, 2)
    current_distances: torch.Tensor,   # (N, N)  diagonal = inf
    config:            CoordinationConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:

    actions_out = actions.clone()

    leader_mask  = (config.robot_types == 0)
    leader_idx   = leader_mask.nonzero(as_tuple=True)[0]

    actions_out[leader_idx, IDX_LINEAR_VEL] = torch.clamp(actions_out[leader_idx, IDX_LINEAR_VEL], max=-0.5)
    actions_out[leader_idx, IDX_ANGULAR_VEL] = torch.clamp(actions_out[leader_idx, IDX_ANGULAR_VEL], min=-0.25,max=0.25)

    formation_violated = (current_distances[0][leader_idx] > config.initial_distances[leader_idx]).any(dim=1)
    config.set_formation_violated_flag(formation_violated)
    rover_with_max_distance = torch.argmax(current_distances[0][leader_idx][0][1:]) + 1 
    config.set_rover_with_max_distance(rover_with_max_distance)

    formation_restored = config.is_formation_restored(current_distances[0][leader_idx], config.initial_distances[leader_idx])
    # (current_distances[0][leader_idx] < config.initial_distances[leader_idx]).any(dim=-1)
    config.unset_formation_violated_flag(formation_restored)
       
    waiting = config.get_formation_flag()
    # print(f"Formation Violated:{ formation_violated.item()}\nFormation restored: {formation_restored.item()} \nWaiting: {waiting}")

    if waiting:
        actions_out[leader_idx, IDX_LINEAR_VEL] = -1
        actions_out[leader_idx, IDX_ANGULAR_VEL] = 0.0



    # current_distances[0][leader_idx] > config.initial_distances[leader_idx]

    return actions_out, formation_violated




# =============================================================================
# RULE 2 — Obstacle sharing + angular velocity arbitration
# =============================================================================
def apply_obstacle_rule(
    states:       torch.Tensor,   # (N, 13)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Rule 2a — Obstacle broadcast:
        If any robot detects an obstacle, the closest detected obstacle's
        (dist, angle, detected=1) is written into every robot's obstacle state.

    Rule 2b — Angular velocity arbitration:
        After broadcasting, for each robot:
          * |w| <= delta_w  ->  keep own angular velocity (safe to execute)
          * |w| >  delta_w  ->  followers use weighted consensus with the leader;
                                leaders keep their own velocity (they are the reference)

    Parameters
    ----------
    states      : (N, 13) current state tensor
    robot_types : (N,)    0 for leader, 1 for follower
    config      : CoordinationConfig

    Returns
    -------
    states_out        : (N, 13) updated states
    obstacle_shared   : (N,)    bool — True for all robots when broadcast occurred
    consensus_applied : (N,)    bool — True for followers where consensus was used
    leader_vel_applied: (N,)    bool — True for leaders whose |w| > delta_w
    """
    N = states.shape[0]
    states_out         = states.clone()
    obstacle_shared    = torch.zeros(N, dtype=torch.bool)
    
    obs_detected_any = (states_out[:, IDX_OBS_DET] > 0.5).any()

    if obs_detected_any:
        # ── 2a: broadcast the closest detected obstacle ──────────────────────
        obs_dists = states_out[:, IDX_OBS_DIST].clone()
        obs_dists[states_out[:, IDX_OBS_DET] <= 0.5] = float("inf")  # mask undetected
        closest = obs_dists.argmin()

        states_out[:, IDX_OBS_DIST]  = states_out[closest, IDX_OBS_DIST]
        states_out[:, IDX_OBS_ANGLE] = states_out[closest, IDX_OBS_ANGLE]
        states_out[:, IDX_OBS_DET]   = 1.0
        obstacle_shared[:] = True

    return states_out, obstacle_shared,


def apply_obstacle_rule2(
    states:       torch.Tensor,   # (N, 13)
    env
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Rule 2a — Obstacle broadcast:
        If any robot detects an obstacle, the closest detected obstacle's
        (dist, angle, detected=1) is written into every robot's obstacle state.

    Rule 2b — Angular velocity arbitration:
        After broadcasting, for each robot:
          * |w| <= delta_w  ->  keep own angular velocity (safe to execute)
          * |w| >  delta_w  ->  followers use weighted consensus with the leader;
                                leaders keep their own velocity (they are the reference)

    Parameters
    ----------
    states      : (N, 13) current state tensor
    robot_types : (N,)    0 for leader, 1 for follower
    config      : CoordinationConfig

    Returns
    -------
    states_out        : (N, 13) updated states
    obstacle_shared   : (N,)    bool — True for all robots when broadcast occurred
    consensus_applied : (N,)    bool — True for followers where consensus was used
    leader_vel_applied: (N,)    bool — True for leaders whose |w| > delta_w
    """
    N = states.shape[0]
    states_out         = states.clone()
    obstacle_replaced    = torch.zeros(0, dtype=torch.bool)

    rovers_distances = env.rover_mngr.get_rover_2_rover_distance(mode='2d')
    neigh_close = (rovers_distances[0][0] < 0.3).any()


    if neigh_close:
        distances = rovers_distances[0][0].clone()
        closest = distances.argmin()
        rovers_positions = env.rover_mngr.get_rovers_pos(to_tensor=True, mode='2d')
        pos = rovers_positions[0][closest].unsqueeze(0)
        angle_2_neigh = env._get_angle_to_feature(pos)/torch.pi 
        states_out[0, IDX_OBS_DIST]  = distances[closest]
        states_out[0, IDX_OBS_ANGLE] = angle_2_neigh
        states_out[0, IDX_OBS_DET]   = 1.0
        obstacle_replaced[0] = True

    return states_out, obstacle_replaced,


def apply_obstacle_rule3(
    states:       torch.Tensor,   # (N, 13)
    config:     CoordinationConfig,
    env:        GS_BaseEnv
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Rule 2a — Obstacle broadcast:
        If any robot detects an obstacle, the closest detected obstacle's
        (dist, angle, detected=1) is written into every robot's obstacle state.

    Rule 2b — Angular velocity arbitration:
        After broadcasting, for each robot:
          * |w| <= delta_w  ->  keep own angular velocity (safe to execute)
          * |w| >  delta_w  ->  followers use weighted consensus with the leader;
                                leaders keep their own velocity (they are the reference)

    Parameters
    ----------
    states      : (N, 13) current state tensor
    robot_types : (N,)    0 for leader, 1 for follower
    config      : CoordinationConfig

    Returns
    -------
    states_out        : (N, 13) updated states
    obstacle_shared   : (N,)    bool — True for all robots when broadcast occurred
    consensus_applied : (N,)    bool — True for followers where consensus was used
    leader_vel_applied: (N,)    bool — True for leaders whose |w| > delta_w
    """
    N = states.shape[0]
    states_out         = states.clone()
    obstacle_replaced    = torch.zeros(N, dtype=torch.bool)

    leader_mask  = (config.robot_types == 0)
    follower_mask= (config.robot_types == 1)
    leader_idx   = leader_mask.nonzero(as_tuple=True)[0]
    followers_idx   = follower_mask.nonzero(as_tuple=True)[0]


    # obs_detected_idx = (states_out[:, IDX_OBS_DET] > 0.5) # an object has been detected

    # obs_far_idx = (states_out[:,IDX_OBS_DIST] > 0.5) & obs_detected_idx

    # states_out[obs_far_idx,IDX_OBS_DIST] = 0.4
    # obstacle_replaced[obs_detected_idx] = True



    if states_out[leader_idx, IDX_OBS_DET]:
        states_out[leader_idx, IDX_OBS_DIST]  = 0.4
        obstacle_replaced[leader_idx] = True


    if (torch.abs(states_out[followers_idx,IDX_OBS_ANGLE]) > 0.5).any():
        rovers_angle_idx = (torch.abs(states_out[:,IDX_OBS_ANGLE]) > 0.5)
        rovers_angle_idx[leader_idx] = False
        states_out[rovers_angle_idx,IDX_OBS_ANGLE] = 0.0
        states_out[rovers_angle_idx,IDX_OBS_DIST] = 1.0
        states_out[rovers_angle_idx,IDX_OBS_DET] = 0.0
        obstacle_replaced[rovers_angle_idx] = True

    # rovers_distances = env.rover_mngr.get_rover_2_rover_distance(mode='2d')
    # neigh_close = (rovers_distances[0][0] < 0.3).any()


    # if neigh_close:
    #     distances = rovers_distances[0][0].clone()
    #     closest = distances.argmin()
    #     rovers_positions = env.rover_mngr.get_rovers_pos(to_tensor=True, mode='2d')
    #     pos = rovers_positions[0][closest].unsqueeze(0)
    #     angle_2_neigh = env._get_angle_to_feature(pos)/torch.pi 
    #     states_out[0, IDX_OBS_DIST]  = distances[closest]
    #     states_out[0, IDX_OBS_ANGLE] = angle_2_neigh
    #     states_out[0, IDX_OBS_DET]   = 1.0
    #     obstacle_replaced[0] = True

    return states_out, obstacle_replaced,


def apply_angular_velocity_arbitration_rule(
    actions:       torch.Tensor,   # (N, 13)
    config:       CoordinationConfig,
    obstacle_shared: torch.Tensor
    )-> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
     
    N = actions.shape[0]
    actions_out         = actions.clone()

    consensus_applied  = torch.zeros(N, dtype=torch.bool)
    leader_vel_applied = torch.zeros(N, dtype=torch.bool)
    
    leader_mask  = (config.robot_types == 0)
    follower_mask= (config.robot_types == 1)
    leader_idx   = leader_mask.nonzero(as_tuple=True)[0]


    if obstacle_shared.any():
        # ── 2b: angular velocity arbitration ─────────────────────────────────
        w = actions_out[:, IDX_ANGULAR_VEL].clone()

        # Reference: leader mean angular velocity, or fleet mean if no leader
        w_leader = w[leader_idx].mean() if leader_idx.numel() > 0 else w.mean()

        large_w = w.abs() > config.delta_w   # (N,) robots that need arbitration

        # Weighted consensus for followers with large |w|
        w_consensus = (
            config.consensus_weight * w
            + (1.0 - config.consensus_weight) * w_leader
        )
        w_new = w.clone()
        w_new = torch.where(large_w & follower_mask, w_consensus, w_new)
        # Leaders retain their own angular velocity

        actions_out[:, IDX_ANGULAR_VEL] = w_new
        consensus_applied  = large_w & follower_mask
        leader_vel_applied = large_w & leader_mask


    return  actions_out, consensus_applied, leader_vel_applied


def apply_angular_velocity_arbitration_rule2(
    states:         torch.Tensor,
    actions:       torch.Tensor,   # (N, 13)
    config:       CoordinationConfig,
    )-> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
     
    N = actions.shape[0]
    actions_out         = actions.clone()
    states_out          = states.clone()

    obs_detected = (states_out[0, IDX_OBS_DET] > 0.5).any()

    consensus_applied = False
    leader_vel_applied = False

    if obs_detected:
        consensus_applied = True
        leader_vel_applied = True
        actions_out[:, IDX_LINEAR_VEL] = actions_out[0, IDX_LINEAR_VEL]/2

    return  actions_out, consensus_applied, leader_vel_applied


    consensus_applied  = torch.zeros(N, dtype=torch.bool)
    leader_vel_applied = torch.zeros(N, dtype=torch.bool)
    
    leader_mask  = (config.robot_types == 0)
    follower_mask= (config.robot_types == 1)
    leader_idx   = leader_mask.nonzero(as_tuple=True)[0]


    if obstacle_shared.any():
        # ── 2b: angular velocity arbitration ─────────────────────────────────
        w = actions_out[:, IDX_ANGULAR_VEL].clone()

        # Reference: leader mean angular velocity, or fleet mean if no leader
        w_leader = w[leader_idx].mean() if leader_idx.numel() > 0 else w.mean()

        large_w = w.abs() > config.delta_w   # (N,) robots that need arbitration

        # Weighted consensus for followers with large |w|
        w_consensus = (
            config.consensus_weight * w
            + (1.0 - config.consensus_weight) * w_leader
        )
        w_new = w.clone()
        w_new = torch.where(large_w & follower_mask, w_consensus, w_new)
        # Leaders retain their own angular velocity

        actions_out[:, IDX_ANGULAR_VEL] = w_new
        consensus_applied  = large_w & follower_mask
        leader_vel_applied = large_w & leader_mask


    return  actions_out, consensus_applied, leader_vel_applied


# =============================================================================
# RULE 3 — Follower neighbor override
# =============================================================================
def apply_neighbor_override_rule(
    states:            torch.Tensor,   # (N, 13)
    current_distances: torch.Tensor,   # (N, N)  diagonal = inf
    config:       CoordinationConfig, 
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Rule 3: For each follower, if its current distance to the leader exceeds
    the initial stored distance, override its neighbor state with the leader's
    position information:
        neighbor_dist  <- current measured distance to leader
        neighbor_angle <- leader's goal_angle  (best heading proxy available)
        neighbor_det   <- 1  (force detection)

    Parameters
    ----------
    states             : (N, 13) current state tensor
    robot_types        : (N,)    0 for leader, 1 for follower
    initial_distances  : (N, N)  stored initial pairwise distances (diag = inf)
    current_distances  : (N, N)  live pairwise distances           (diag = inf)

    Returns
    -------
    states_out         : (N, 13) updated states
    neighbor_overridden: (N,)    bool — True for followers where override fired
    """
    N = states.shape[0]
    states_out          = states.clone()
    neighbor_overridden = torch.zeros(N, dtype=torch.bool)

    leader_mask  = (config.robot_types == 0)
    follower_mask= (config.robot_types == 1)
    leader_idx   = leader_mask.nonzero(as_tuple=True)[0]

    if leader_idx.numel() == 0 or not follower_mask.any():
        return states_out, neighbor_overridden

    # Use the first leader as the reference
    ref_leader   = leader_idx[0].item()
    follower_idx = follower_mask.nonzero(as_tuple=True)[0]

    current_distances_cpy = current_distances.clone()
    current_distances_cpy = current_distances_cpy[0]
    for f in follower_idx:
        f = f.item()
        d_current = current_distances_cpy[f, ref_leader]
        d_initial = config.initial_distances[f, ref_leader]

        if d_current > d_initial:
            states_out[f, IDX_NEIGH_DIST]  = d_current
            states_out[f, IDX_NEIGH_ANGLE] = states_out[ref_leader, IDX_GOAL_ANGLE]
            states_out[f, IDX_NEIGH_DET]   = 1.0
            neighbor_overridden[f]          = True

    return states_out, neighbor_overridden

def apply_goal_rule(
         env: GS_BaseEnv, 
         actions: torch.Tensor
         ):

    actions_out = actions.clone()

    distance_2_target = env._temp_target_distance.clone()
    goal_reached = torch.zeros(1,dtype=torch.bool)

    if distance_2_target[0][0] < 0.1:
        actions_out[0, IDX_LINEAR_VEL] = -1
        actions_out[0, IDX_ANGULAR_VEL] = 0.0
        goal_reached[0] = True
    return actions_out, goal_reached



# =============================================================================
# Orchestrator — calls all rules in sequence
# =============================================================================
def coordinate_multi_robot(
    env:               GS_BaseEnv,
    states:            torch.Tensor,
    current_distances: torch.Tensor,
    config:            CoordinationConfig = None,
    coordinate:        bool = False
) -> Tuple[torch.Tensor, dict]:
    """
    Apply all three coordination rules to a fleet of N robots.

    Parameters
    ----------
    states             : (N, 13)  full state tensors (NN outputs)
    current_distances  : (N, N)   current pairwise distances        (diag = inf)
    config             : CoordinationConfig  (uses defaults if None)

    Returns
    -------
    adjusted_states : (N, 13)  states after all coordination rules
    info            : dict     per-robot diagnostic flags for each rule
    """


    N = states.shape[0]
    assert states.shape            == (N, STATE_DIM), f"Expected ({N},{STATE_DIM})"

    if coordinate:

        # ── obstacle sharing ──────────────
        # s, obstacle_shared = apply_obstacle_rule(states)
        # ── follower neighbor override ───────────────────────────────────
        # s, neighbor_overridden = apply_neighbor_override_rule(states, current_distances, config)

        states, obstacle_shared = apply_obstacle_rule3(states, config, env)
        actions = config.process_formation_states_func(config.params, config.leader_agent, config.follower_agent, states, env)



        # ── angular velocity arbitration ──────────────
        # actions, consensus_applied, leader_vel_applied = apply_angular_velocity_arbitration_rule(actions, config, obstacle_shared)

        # actions, consensus_applied, leader_vel_applied = apply_angular_velocity_arbitration_rule2(states, actions, config)
        
        # ── Formation maintenance ────────────────────────────────────────
        # actions, formation_violated = apply_formation_rule(actions, current_distances, config)
        actions, formation_violated = apply_formation_rule3(actions, current_distances, config)
        
        actions, goal_reached = apply_goal_rule(env, actions)

        # actions, formation_violated = apply_formation_rule(actions, current_distances, config)

        info = {        # "formation_violated":  formation_violated,
        # "obstacle_shared":     obstacle_shared,
        # "consensus_applied":   consensus_applied,
        # "leader_vel_applied":  leader_vel_applied,
        # "neighbor_overridden": neighbor_overridden,
        }
        
      
    
    else:
        actions = config.process_formation_states_func(config.params, config.leader_agent, config.follower_agent, states, env)

        # actions[0, IDX_LINEAR_VEL] = torch.clamp(actions[0, IDX_LINEAR_VEL], max=-0.5)
        # actions[0, IDX_ANGULAR_VEL] = torch.clamp(actions[0, IDX_ANGULAR_VEL], min=-0.25,max=0.25)
        info = {}

    # # ── Final velocity clamping ───────────────────────────────────────────────
    # s = clamp_velocities(s, config)

    
    return actions, info


# =============================================================================
# Minimal integration example
# =============================================================================
if __name__ == "__main__":
    torch.manual_seed(0)

    N = 4  # 1 leader + 3 followers
    robot_types = torch.tensor([0, 1, 1, 1])   # 0 = leader, 1 = follower

    # Simulate NN outputs: random states within valid ranges
    states = torch.zeros(N, STATE_DIM)
    states[:, IDX_VEL_X]      = torch.rand(N)
    states[:, IDX_VEL_Y]      = torch.rand(N)
    states[:, IDX_VEL_W]      = torch.rand(N) * 2 - 1
    states[:, IDX_GOAL_DIST]  = torch.rand(N) * 5
    states[:, IDX_GOAL_ANGLE] = torch.rand(N) * 2 * 3.14159 - 3.14159
    states[:, IDX_NEIGH_DIST] = torch.rand(N) * 3
    states[:, IDX_NEIGH_ANGLE]= torch.rand(N) * 2 * 3.14159 - 3.14159
    states[:, IDX_NEIGH_DET]  = (torch.rand(N) > 0.5).float()
    states[:, IDX_FC_DIST]    = torch.rand(N) * 3
    states[:, IDX_FC_ANGLE]   = torch.rand(N) * 2 * 3.14159 - 3.14159

    # Enforce leader / follower role constraints
    states[0, IDX_NEIGH_DIST:IDX_NEIGH_DET+1] = 0.0   # leader: no neighbor info
    states[0, IDX_FC_DIST:IDX_FC_ANGLE+1]     = 0.0   # leader: no fc info
    states[1:, IDX_GOAL_DIST:IDX_GOAL_ANGLE+1]= 0.0   # followers: no goal info

    # Inject obstacle on robot 2 with a large angular velocity
    states[2, IDX_OBS_DET]  = 1.0
    states[2, IDX_OBS_DIST] = 0.8
    states[2, IDX_OBS_ANGLE]= 0.4
    states[2, IDX_VEL_W]    = 0.9   # exceeds delta_w -> consensus triggered

    # Distance matrices (diagonal = inf: a robot never compares with itself)
    inf = float("inf")
    d0 = torch.tensor([
        [inf, 1.0, 1.0, 1.4],
        [1.0, inf, 1.0, 1.0],
        [1.0, 1.0, inf, 1.0],
        [1.4, 1.0, 1.0, inf],
    ])
    d_curr = d0.clone()
    d_curr[3, 0] = 1.8   # follower 3 drifted from leader -> rules 1 & 3 fire
    d_curr[0, 3] = 1.8

    cfg = CoordinationConfig(delta_w=0.15, consensus_weight=0.6)

    print("=" * 60)
    print("States BEFORE coordination:")
    print(f"  vel_x    : {[round(v,3) for v in states[:, IDX_VEL_X].tolist()]}")
    print(f"  vel_w    : {[round(v,3) for v in states[:, IDX_VEL_W].tolist()]}")
    print(f"  obs_det  : {states[:, IDX_OBS_DET].tolist()}")
    print(f"  neigh_det: {states[:, IDX_NEIGH_DET].tolist()}")

    adj, info = coordinate_multi_robot(states, robot_types, d0, d_curr, cfg)

    print("\nStates AFTER coordination:")
    print(f"  vel_x     : {[round(v,3) for v in adj[:, IDX_VEL_X].tolist()]}")
    print(f"  vel_w     : {[round(v,3) for v in adj[:, IDX_VEL_W].tolist()]}")
    print(f"  obs_det   : {adj[:, IDX_OBS_DET].tolist()}")
    print(f"  neigh_det : {adj[:, IDX_NEIGH_DET].tolist()}")
    print(f"  neigh_dist: {[round(v,3) for v in adj[:, IDX_NEIGH_DIST].tolist()]}")

    print("\nDiagnostic flags:")
    for k, v in info.items():
        print(f"  {k}: {v.tolist()}")
    print("=" * 60)
