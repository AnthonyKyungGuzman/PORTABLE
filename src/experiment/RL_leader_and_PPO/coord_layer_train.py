# """
# Multi-Robot Leader-Follower Coordination with PyTorch
# ======================================================
# State vector x (13 states):
#   [0]   vel_x          - linear velocity x
#   [1]   vel_y          - linear velocity y
#   [2]   vel_w          - angular velocity
#   [3]   goal_dist      - distance to goal
#   [4]   goal_angle     - angle to goal
#   [5]   neighbor_dist  - distance to neighbor
#   [6]   neighbor_angle - angle to neighbor
#   [7]   neighbor_det   - neighbor detected (0/1)
#   [8]   obs_dist       - obstacle distance
#   [9]   obs_angle      - obstacle angle
#   [10]  obs_det        - obstacle detected (0/1)
#   [11]  fc_dist        - formation center distance
#   [12]  fc_angle       - formation center angle

# Leader:  states [5,6,7] (neighbor) and [11,12] (fc) are always 0
# Follower: states [3,4] (goal) are always 0
# """

# import torch
# from dataclasses import dataclass
# from typing import Tuple
# from env.gs_base_env import GS_BaseEnv
# from enum import Enum

# # ── State indices ────────────────────────────────────────────────────────────
# IDX_VEL_X         = 0
# IDX_VEL_Y         = 1
# IDX_VEL_W         = 2
# IDX_GOAL_DIST     = 3
# IDX_GOAL_ANGLE    = 4
# IDX_NEIGH_DIST    = 5
# IDX_NEIGH_ANGLE   = 6
# IDX_NEIGH_DET     = 7
# IDX_OBS_DIST      = 8
# IDX_OBS_ANGLE     = 9
# IDX_OBS_DET       = 10
# IDX_FC_DIST       = 11
# IDX_FC_ANGLE      = 12

# STATE_DIM = 13

# # ── Action indices ────────────────────────────────────────────────────────────
# IDX_LINEAR_VEL        = 0
# IDX_ANGULAR_VEL       = 1

# ACTION_DIM = 2


# class States(Enum):
#     IDX_VEL_X         = 0
#     IDX_VEL_Y         = 1
#     IDX_VEL_W         = 2
#     IDX_GOAL_DIST     = 3
#     IDX_GOAL_ANGLE    = 4
#     IDX_NEIGH_DIST    = 5
#     IDX_NEIGH_ANGLE   = 6
#     IDX_NEIGH_DET     = 7
#     IDX_OBS_DIST      = 8
#     IDX_OBS_ANGLE     = 9
#     IDX_OBS_DET       = 10
#     IDX_FC_DIST       = 11
#     IDX_FC_ANGLE      = 12

#     STATE_DIM = 13



# @dataclass
# class CoordinationConfig:
#     """Tunable hyperparameters for the coordination policy."""
#     delta_w: float = 0.001          # angular velocity threshold for obstacle avoidance
#     max_linear_vel: float = 1.0    # clamp ceiling  [0, 1]
#     reduced_linear_vel: float = -0.5 # velocity when formation distance is exceeded, given that it will later be restricted to values between 0 and 1
#     consensus_weight: float = 0.0  # α  in  w_out = α·w_agent + (1-α)·w_leader
#     vel_x_index: int = IDX_VEL_X
#     vel_w_index: int = IDX_VEL_W
#     formation_violated: bool = False
#     max_step_wait: int = 10 
#     step_wait: int = 0
#     max_distance: float = 0.2
#     is_max_rover_distance_set: bool = False


#     def set_initial_distances(self, distances):
#         self.initial_distances = distances

#     def set_robot_types(self, robot_types):
#         self.robot_types = robot_types
    
#     def set_process_formation_states_func(self, process_formation_states_func):
#         self.process_formation_states_func = process_formation_states_func
    
#     def set_leader_agent(self, leader_agent):
#         self.leader_agent = leader_agent
    
#     def set_follower_agent(self, follower_agent):
#         self.follower_agent = follower_agent

#     def set_params(self, params):
#         self.params = params
    
#     def set_num_agents(self, num_agents):
#         self.n_agents = num_agents
    
#     def set_num_envs(self, num_envs):
#         self.n_envs = num_envs
    
#     def wait_formation(self):
#         waiting = False

#         if self.step_wait == self.max_step_wait:
#             self.step_wait = 0
#             self.formation_violated = False
            
#         if self.formation_violated:
#             self.step_wait += 1
#             waiting = True

#         return waiting

#     def set_formation_violated_flag(self, formation_violated):

#         if self.formation_violated:
#             return
        
#         self.formation_violated = formation_violated

#     def get_formation_flag(self):

#         return self.formation_violated

#     def unset_formation_violated_flag(self, formation_restored):

#         if formation_restored:
#             self.formation_violated = False
#             self.is_max_rover_distance_set = False

        
#     def set_rover_with_max_distance(self, max_distance_rover):

#         if self.formation_violated:
#             if not self.is_max_rover_distance_set:
#                 self.max_rover_distance_idx = max_distance_rover
#                 self.is_max_rover_distance_set = True
        
#     def is_formation_restored(self, curr_distances, init_distances):
#         formation_restored = False

#         if self.formation_violated and self.is_max_rover_distance_set:
#             diff = torch.abs(curr_distances[0][self.max_rover_distance_idx] - init_distances[0][self.max_rover_distance_idx])
#             formation_restored = (curr_distances[0][self.max_rover_distance_idx] < init_distances[0][self.max_rover_distance_idx]) & (diff>= self.max_distance)
            
#         return formation_restored



# def apply_formation_rule(
#     actions:            torch.Tensor,   # (N, 2)
#     current_distances: torch.Tensor,   # (N, N)  diagonal = inf
#     config:            CoordinationConfig,
# ) -> Tuple[torch.Tensor, torch.Tensor]:

#     actions_out = actions.clone()

#     actions_3d = actions_out.reshape(config.n_envs, config.n_agents, STATE_DIM)

#     leader_mask  = (config.robot_types == 0)
#     leader_idx   = leader_mask.nonzero(as_tuple=True)[0]

#     actions_out[leader_idx, IDX_LINEAR_VEL] = torch.clamp(actions_out[leader_idx, IDX_LINEAR_VEL], max=-0.5)
#     actions_out[leader_idx, IDX_ANGULAR_VEL] = torch.clamp(actions_out[leader_idx, IDX_ANGULAR_VEL], min=-0.25,max=0.25)

#     formation_violated = (current_distances[0][leader_idx] > config.initial_distances[leader_idx]).any(dim=1)
#     config.set_formation_violated_flag(formation_violated)
#     rover_with_max_distance = torch.argmax(current_distances[0][leader_idx][0][1:]) + 1 
#     config.set_rover_with_max_distance(rover_with_max_distance)

#     formation_restored = config.is_formation_restored(current_distances[0][leader_idx], config.initial_distances[leader_idx])
#     # (current_distances[0][leader_idx] < config.initial_distances[leader_idx]).any(dim=-1)
#     config.unset_formation_violated_flag(formation_restored)
       
#     waiting = config.get_formation_flag()
#     # print(f"Formation Violated:{ formation_violated.item()}\nFormation restored: {formation_restored.item()} \nWaiting: {waiting}")

#     if waiting:
#         actions_out[leader_idx, IDX_LINEAR_VEL] = -1
#         actions_out[leader_idx, IDX_ANGULAR_VEL] = 0.0



#     # current_distances[0][leader_idx] > config.initial_distances[leader_idx]

#     return actions_out, formation_violated



# def apply_obstacle_rule(
#     states:       torch.Tensor,   # (N, 13)
#     config:     CoordinationConfig,
#     env:        GS_BaseEnv
# ) -> Tuple[torch.Tensor, torch.Tensor]:
#     """
#     Rule 2a — Obstacle broadcast:
#         If any robot detects an obstacle, the closest detected obstacle's
#         (dist, angle, detected=1) is written into every robot's obstacle state.

#     Rule 2b — Angular velocity arbitration:
#         After broadcasting, for each robot:
#           * |w| <= delta_w  ->  keep own angular velocity (safe to execute)
#           * |w| >  delta_w  ->  followers use weighted consensus with the leader;
#                                 leaders keep their own velocity (they are the reference)

#     Parameters
#     ----------
#     states      : (N, 13) current state tensor
#     robot_types : (N,)    0 for leader, 1 for follower
#     config      : CoordinationConfig

#     Returns
#     -------
#     states_out        : (N, 13) updated states
#     obstacle_shared   : (N,)    bool — True for all robots when broadcast occurred
#     consensus_applied : (N,)    bool — True for followers where consensus was used
#     leader_vel_applied: (N,)    bool — True for leaders whose |w| > delta_w
#     """
#     N = states.shape[0]
#     states_out         = states.clone()
#     obstacle_replaced    = torch.zeros(N, dtype=torch.bool)

#     leader_mask  = (config.robot_types == 0)
#     follower_mask= (config.robot_types == 1)
#     leader_idx   = leader_mask.nonzero(as_tuple=True)[0]
#     followers_idx   = follower_mask.nonzero(as_tuple=True)[0]


#     # obs_detected_idx = (states_out[:, IDX_OBS_DET] > 0.5) # an object has been detected

#     # obs_far_idx = (states_out[:,IDX_OBS_DIST] > 0.5) & obs_detected_idx

#     # states_out[obs_far_idx,IDX_OBS_DIST] = 0.4
#     # obstacle_replaced[obs_detected_idx] = True



#     if states_out[leader_idx, IDX_OBS_DET]:
#         states_out[leader_idx, IDX_OBS_DIST]  = 0.4
#         obstacle_replaced[leader_idx] = True


#     if (torch.abs(states_out[followers_idx,IDX_OBS_ANGLE]) > 0.5).any():
#         rovers_angle_idx = (torch.abs(states_out[:,IDX_OBS_ANGLE]) > 0.5)
#         rovers_angle_idx[leader_idx] = False
#         states_out[rovers_angle_idx,IDX_OBS_ANGLE] = 0.0
#         states_out[rovers_angle_idx,IDX_OBS_DIST] = 1.0
#         states_out[rovers_angle_idx,IDX_OBS_DET] = 0.0
#         obstacle_replaced[rovers_angle_idx] = True

#     # rovers_distances = env.rover_mngr.get_rover_2_rover_distance(mode='2d')
#     # neigh_close = (rovers_distances[0][0] < 0.3).any()


#     # if neigh_close:
#     #     distances = rovers_distances[0][0].clone()
#     #     closest = distances.argmin()
#     #     rovers_positions = env.rover_mngr.get_rovers_pos(to_tensor=True, mode='2d')
#     #     pos = rovers_positions[0][closest].unsqueeze(0)
#     #     angle_2_neigh = env._get_angle_to_feature(pos)/torch.pi 
#     #     states_out[0, IDX_OBS_DIST]  = distances[closest]
#     #     states_out[0, IDX_OBS_ANGLE] = angle_2_neigh
#     #     states_out[0, IDX_OBS_DET]   = 1.0
#     #     obstacle_replaced[0] = True

#     return states_out, obstacle_replaced,


# def apply_goal_rule(
#          env: GS_BaseEnv, 
#          actions: torch.Tensor
#          ):

#     actions_out = actions.clone()

#     distance_2_target = env._temp_target_distance.clone()
#     goal_reached = torch.zeros(1,dtype=torch.bool)

#     if distance_2_target[0][0] < 0.1:
#         actions_out[0, IDX_LINEAR_VEL] = -1
#         actions_out[0, IDX_ANGULAR_VEL] = 0.0
#         goal_reached[0] = True
#     return actions_out, goal_reached



# # =============================================================================
# # Orchestrator — calls all rules in sequence
# # =============================================================================
# def coordinate_multi_robot(
#     env:               GS_BaseEnv,
#     states:            torch.Tensor,
#     current_distances: torch.Tensor,
#     config:            CoordinationConfig = None,
#     coordinate:        bool = False
# ) -> Tuple[torch.Tensor, dict]:
#     """
#     Apply all three coordination rules to a fleet of N robots.

#     Parameters
#     ----------
#     states             : (N, 13)  full state tensors (NN outputs)
#     current_distances  : (N, N)   current pairwise distances        (diag = inf)
#     config             : CoordinationConfig  (uses defaults if None)

#     Returns
#     -------
#     adjusted_states : (N, 13)  states after all coordination rules
#     info            : dict     per-robot diagnostic flags for each rule
#     """


#     N = states.shape[0]
#     assert states.shape            == (N, STATE_DIM), f"Expected ({N},{STATE_DIM})"

#     if coordinate:

#         # states, obstacle_shared = apply_obstacle_rule(states, config, env)
#         actions = config.process_formation_states_func(config.params, config.leader_agent, config.follower_agent, states, env)
#         actions, formation_violated = apply_formation_rule(actions, current_distances, config)
#         actions, goal_reached = apply_goal_rule(env, actions)


#         info = {        # "formation_violated":  formation_violated,
#         # "obstacle_shared":     obstacle_shared,
#         # "consensus_applied":   consensus_applied,
#         # "leader_vel_applied":  leader_vel_applied,
#         # "neighbor_overridden": neighbor_overridden,
#         }
        
#     else:
#         actions = config.process_formation_states_func(config.params, config.leader_agent, config.follower_agent, states, env)

#         # actions[0, IDX_LINEAR_VEL] = torch.clamp(actions[0, IDX_LINEAR_VEL], max=-0.5)
#         # actions[0, IDX_ANGULAR_VEL] = torch.clamp(actions[0, IDX_ANGULAR_VEL], min=-0.25,max=0.25)
#         info = {}

#     # # ── Final velocity clamping ───────────────────────────────────────────────
#     # s = clamp_velocities(s, config)

    
#     return actions, info

### *************************************************************************************************************************************************************************************************************

"""
Multi-Robot Leader-Follower Coordination with PyTorch — multi-env edition
=========================================================================
Tensor layout
-------------
  states            : (n_envs * n_agents, 13)   flattened across envs
  actions           : (n_envs * n_agents,  2)   flattened across envs
  current_distances : (n_envs, n_agents, n_agents)   per-env pairwise distances
                      diagonal must be inf so self-comparison is always False

State vector x (13 states):
  [0]  vel_x           [1]  vel_y           [2]  vel_w
  [3]  goal_dist       [4]  goal_angle
  [5]  neighbor_dist   [6]  neighbor_angle  [7]  neighbor_det
  [8]  obs_dist        [9]  obs_angle       [10] obs_det
  [11] fc_dist         [12] fc_angle

Leader:   states [5,6,7] and [11,12] are always 0
Follower: states [3,4]   are always 0
"""

import torch
from dataclasses import dataclass, field
from typing import Tuple, Callable, Any
from enum import Enum

# ---------------------------------------------------------------------------
# State / action indices
# ---------------------------------------------------------------------------
IDX_VEL_X      = 0
IDX_VEL_Y      = 1
IDX_VEL_W      = 2
IDX_GOAL_DIST  = 3
IDX_GOAL_ANGLE = 4
IDX_NEIGH_DIST = 5
IDX_NEIGH_ANGLE= 6
IDX_NEIGH_DET  = 7
IDX_OBS_DIST   = 8
IDX_OBS_ANGLE  = 9
IDX_OBS_DET    = 10
IDX_FC_DIST    = 11
IDX_FC_ANGLE   = 12

STATE_DIM  = 13

IDX_LINEAR_VEL  = 0
IDX_ANGULAR_VEL = 1
ACTION_DIM = 2


class States(Enum):
    IDX_VEL_X      = 0;  IDX_VEL_Y      = 1;  IDX_VEL_W      = 2
    IDX_GOAL_DIST  = 3;  IDX_GOAL_ANGLE = 4
    IDX_NEIGH_DIST = 5;  IDX_NEIGH_ANGLE= 6;  IDX_NEIGH_DET  = 7
    IDX_OBS_DIST   = 8;  IDX_OBS_ANGLE  = 9;  IDX_OBS_DET    = 10
    IDX_FC_DIST    = 11; IDX_FC_ANGLE   = 12; STATE_DIM      = 13


# ---------------------------------------------------------------------------
# Helper: flat index  →  (env_idx, agent_idx)
# ---------------------------------------------------------------------------
def _flat_to_env_agent(flat_idx: int, n_agents: int) -> Tuple[int, int]:
    return flat_idx // n_agents, flat_idx % n_agents


def _env_agent_to_flat(env_idx: int, agent_idx: int, n_agents: int) -> int:
    return env_idx * n_agents + agent_idx


# ---------------------------------------------------------------------------
# CoordinationConfig
# ---------------------------------------------------------------------------
@dataclass
class CoordinationConfig:
    """Hyperparameters + mutable coordination state for all environments."""

    # ── policy knobs ─────────────────────────────────────────────────────────
    delta_w:             float = 0.001
    max_linear_vel:      float = 1.0
    reduced_linear_vel:  float = -0.5   # applied to leader when formation broken
    consensus_weight:    float = 0.0    # α  in  w = α·w_agent + (1-α)·w_leader
    max_step_wait:       int   = 10
    max_distance:        float = 0.2    # hysteresis threshold for formation restore
    vel_x_index:         int   = IDX_VEL_X
    vel_w_index:         int   = IDX_VEL_W

    # ── set at runtime (not constructor kwargs) ──────────────────────────────
    n_envs:   int = 1
    n_agents: int = 1

    # per-env mutable state  (shape: n_envs — allocated in set_num_envs)
    # formation_violated[e]          : bool  — formation is currently broken in env e
    # step_wait[e]                   : int   — steps waited so far in env e
    # is_max_rover_distance_set[e]   : bool  — argmax rover has been latched
    # max_rover_distance_idx[e]      : int   — flat agent index of farthest rover
    formation_violated:        torch.Tensor = field(default_factory=lambda: torch.zeros(1, dtype=torch.bool))
    step_wait:                 torch.Tensor = field(default_factory=lambda: torch.zeros(1, dtype=torch.long))
    is_max_rover_distance_set: torch.Tensor = field(default_factory=lambda: torch.zeros(1, dtype=torch.bool))
    max_rover_distance_idx:    torch.Tensor = field(default_factory=lambda: torch.zeros(1, dtype=torch.long))

    # ── injected callables / objects ─────────────────────────────────────────
    process_formation_states_func: Callable = None
    leader_agent:                  Any      = None
    follower_agent:                Any      = None
    params:                        Any      = None
    initial_distances:             torch.Tensor = None   # (n_agents, n_agents)
    robot_types:                   torch.Tensor = None   # (n_agents,)  0=leader, 1=follower

    # ── allocation helpers ───────────────────────────────────────────────────
    def set_num_envs(self, n_envs: int):
        self.n_envs = n_envs
        self.formation_violated        = torch.zeros(n_envs, dtype=torch.bool)
        self.step_wait                 = torch.zeros(n_envs, dtype=torch.long)
        self.is_max_rover_distance_set = torch.zeros(n_envs, dtype=torch.bool)
        self.max_rover_distance_idx    = torch.zeros(n_envs, dtype=torch.long)

    def set_num_agents(self, n_agents: int):
        self.n_agents = n_agents

    def set_initial_distances(self, distances: torch.Tensor):
        """distances : (n_agents, n_agents) — shared across all envs (diagonal = inf)."""
        self.initial_distances = distances

    def set_robot_types(self, robot_types: torch.Tensor):
        """robot_types : (n_agents,)  0 = leader, 1 = follower."""
        self.robot_types = robot_types

    def set_process_formation_states_func(self, fn):  self.process_formation_states_func = fn
    def set_leader_agent(self,  agent):               self.leader_agent  = agent
    def set_follower_agent(self, agent):              self.follower_agent = agent
    def set_params(self, params):                     self.params = params

    # ── per-env formation state machine ──────────────────────────────────────
    def set_formation_violated_flag(self, violated: torch.Tensor):
        """
        violated : (n_envs,) bool
        Only latch True; never overwrite an already-violated env back to False here.
        """
        self.formation_violated = self.formation_violated | violated

    def get_formation_flag(self) -> torch.Tensor:
        """Returns (n_envs,) bool."""
        return self.formation_violated.clone()

    def unset_formation_violated_flag(self, formation_restored: torch.Tensor):
        """
        formation_restored : (n_envs,) bool
        Clears the latch for envs where formation has been restored.
        """
        self.formation_violated        = self.formation_violated & ~formation_restored
        self.is_max_rover_distance_set = self.is_max_rover_distance_set & ~formation_restored

    def set_rover_with_max_distance(self, max_distance_rover: torch.Tensor):
        """
        max_distance_rover : (n_envs,) long — agent index of farthest rover per env.
        Only latches on the first call after formation is broken.
        """
        can_latch = self.formation_violated & ~self.is_max_rover_distance_set
        self.max_rover_distance_idx    = torch.where(can_latch, max_distance_rover,
                                                      self.max_rover_distance_idx)
        self.is_max_rover_distance_set = self.is_max_rover_distance_set | can_latch

    def is_formation_restored(self, curr_distances: torch.Tensor) -> torch.Tensor:
        """
        curr_distances  : (n_envs, n_agents, n_agents)   diagonal = inf
        Returns (n_envs,) bool — True where formation has been restored.
        """
        if self.initial_distances is None:
            return torch.zeros(self.n_envs, dtype=torch.bool)

        restored = torch.zeros(self.n_envs, dtype=torch.bool)

        can_check = self.formation_violated & self.is_max_rover_distance_set
        if not can_check.any():
            return restored

        leader_mask = (self.robot_types == 0)
        leader_idx  = leader_mask.nonzero(as_tuple=True)[0][0].item()   # first leader

        for e in range(self.n_envs):
            if not can_check[e]:
                continue
            rover_j = self.max_rover_distance_idx[e].item()
            d_curr = curr_distances[e, leader_idx, rover_j]
            d_init = self.initial_distances[e, leader_idx, rover_j]
            diff   = torch.abs(d_curr - d_init)
            restored[e] = (d_curr < d_init) & (diff >= self.max_distance)

        return restored

    def wait_formation(self) -> torch.Tensor:
        """
        Advances the wait counter for violated envs.
        Returns (n_envs,) bool — True while the env is in wait-hold.
        """
        # envs that have been waiting long enough → reset
        timed_out = self.formation_violated & (self.step_wait >= self.max_step_wait)
        self.step_wait[timed_out]         = 0
        self.formation_violated[timed_out]= False

        # advance counter for still-violated envs
        self.step_wait[self.formation_violated] += 1

        return self.formation_violated.clone()


# ---------------------------------------------------------------------------
# RULE 1 — Formation maintenance  (multi-env)
# ---------------------------------------------------------------------------
def apply_formation_rule(
    actions:           torch.Tensor,    # (n_envs * n_agents, 2)
    current_distances: torch.Tensor,    # (n_envs, n_agents, n_agents)  diag = inf
    config:            CoordinationConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    For each environment independently:
      • Clamp leader linear velocity to reduced_linear_vel and angular velocity
        to [-0.25, 0.25] as a baseline.
      • If any follower has drifted beyond its initial distance from the leader,
        set the leader's action to (−1, 0) until formation is restored.

    Parameters
    ----------
    actions            : (n_envs * n_agents, 2)
    current_distances  : (n_envs, n_agents, n_agents)  diagonal = inf
    config             : CoordinationConfig

    Returns
    -------
    actions_out        : (n_envs * n_agents, 2)
    formation_violated : (n_envs,) bool
    """
    n_envs   = config.n_envs
    n_agents = config.n_agents

    actions_out = actions.clone()  # (n_envs * n_agents, 2)

    leader_mask = (config.robot_types == 0)          # (n_agents,)
    leader_loc  = leader_mask.nonzero(as_tuple=True)[0][0].item()   # local agent index

    # flat indices of the leader in each env
    leader_flat = torch.tensor(
        [_env_agent_to_flat(e, leader_loc, n_agents) for e in range(n_envs)],
        dtype=torch.long,
    )

    # ── baseline leader clamps (all envs) ────────────────────────────────────
    # actions_out[leader_flat, IDX_LINEAR_VEL]  = torch.clamp(
    #     actions_out[leader_flat, IDX_LINEAR_VEL], max=config.reduced_linear_vel
    # )
    # actions_out[leader_flat, IDX_ANGULAR_VEL] = torch.clamp(
    #     actions_out[leader_flat, IDX_ANGULAR_VEL], min=-0.25, max=0.25
    # )

    # ── check formation per env ───────────────────────────────────────────────
    # current_distances[:, leader_loc, :]  shape: (n_envs, n_agents)
    # initial_distances[leader_loc, :]     shape: (n_agents,)  — broadcast over envs
    d_curr_leader = current_distances[:, leader_loc, :]           # (n_envs, n_agents)
    d_init_leader = config.initial_distances[:,leader_loc, :]       # (n_agents,)

    formation_violated = (d_curr_leader > d_init_leader).any(dim=1)  # (n_envs,)
    config.set_formation_violated_flag(formation_violated)

    # latch the farthest rover (excluding self = inf diagonal)
    d_followers = d_curr_leader.clone()
    d_followers[:, leader_loc] = -float("inf")                    # exclude leader itself
    rover_with_max = torch.argmax(d_followers, dim=1)             # (n_envs,)
    config.set_rover_with_max_distance(rover_with_max)

    # check if formation has been restored
    formation_restored = config.is_formation_restored(current_distances)
    config.unset_formation_violated_flag(formation_restored)

    # ── hold the leader in place for violated envs ───────────────────────────
    waiting = config.get_formation_flag()  # (n_envs,)

    for e in range(n_envs):
        if waiting[e]:
            flat = leader_flat[e]
            actions_out[flat, IDX_LINEAR_VEL]  = -1.0
            actions_out[flat, IDX_ANGULAR_VEL] =  0.0

    return actions_out, formation_violated


# ---------------------------------------------------------------------------
# RULE 2 — Obstacle sharing + angular velocity arbitration  (multi-env)
# ---------------------------------------------------------------------------
def apply_obstacle_rule(
    states: torch.Tensor,          # (n_envs * n_agents, 13)
    config: CoordinationConfig,
    env,                           # GS_BaseEnv (kept for optional future use)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Per environment:
      2a. If the leader detects an obstacle, cap its reported distance to 0.4.
      2b. For followers whose obstacle angle exceeds ±0.5 rad, reset their
          obstacle state (angle=0, dist=1, detected=0) — the obstacle is
          outside their safe steering cone.

    Parameters
    ----------
    states  : (n_envs * n_agents, 13)
    config  : CoordinationConfig
    env     : simulation environment (GS_BaseEnv)

    Returns
    -------
    states_out       : (n_envs * n_agents, 13)
    obstacle_replaced: (n_envs * n_agents,) bool
    """
    n_envs   = config.n_envs
    n_agents = config.n_agents

    states_out        = states.clone()
    obstacle_replaced = torch.zeros(n_envs * n_agents, dtype=torch.bool)

    leader_mask   = (config.robot_types == 0)   # (n_agents,)
    follower_mask = (config.robot_types == 1)   # (n_agents,)
    leader_loc    = leader_mask.nonzero(as_tuple=True)[0][0].item()
    follower_locs = follower_mask.nonzero(as_tuple=True)[0]        # (n_followers,)

    for e in range(n_envs):
        leader_flat    = _env_agent_to_flat(e, leader_loc, n_agents)
        follower_flats = torch.tensor(
            [_env_agent_to_flat(e, f.item(), n_agents) for f in follower_locs],
            dtype=torch.long,
        )

        # 2a — leader obstacle distance cap
        if states_out[leader_flat, IDX_OBS_DET] > 0.5:
            states_out[leader_flat, IDX_OBS_DIST] = 0.4
            obstacle_replaced[leader_flat]         = True

        # 2b — follower obstacle angle filter
        follower_angles = states_out[follower_flats, IDX_OBS_ANGLE]
        wide_angle_mask = follower_angles.abs() > 0.5          # (n_followers,)

        if wide_angle_mask.any():
            bad_flats = follower_flats[wide_angle_mask]
            states_out[bad_flats, IDX_OBS_ANGLE] = 0.0
            states_out[bad_flats, IDX_OBS_DIST]  = 1.0
            states_out[bad_flats, IDX_OBS_DET]   = 0.0
            obstacle_replaced[bad_flats]          = True

    return states_out, obstacle_replaced


# ---------------------------------------------------------------------------
# RULE 3 — Goal reached  (multi-env)
# ---------------------------------------------------------------------------
def apply_goal_rule(
    env,                           # GS_BaseEnv
    actions: torch.Tensor,         # (n_envs * n_agents, 2)
    config:  CoordinationConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Per environment: if the leader is within 0.1 m of the target, stop it.

    Parameters
    ----------
    env     : GS_BaseEnv — provides _temp_target_distance (n_envs, n_agents)
    actions : (n_envs * n_agents, 2)
    config  : CoordinationConfig

    Returns
    -------
    actions_out  : (n_envs * n_agents, 2)
    goal_reached : (n_envs,) bool
    """
    n_envs   = config.n_envs
    n_agents = config.n_agents

    actions_out  = actions.clone()
    goal_reached = torch.zeros(n_envs, dtype=torch.bool)

    leader_mask = (config.robot_types == 0)
    leader_loc  = leader_mask.nonzero(as_tuple=True)[0][0].item()

    # _temp_target_distance is expected shape (n_envs, n_agents)
    distance_2_target = env._temp_target_distance.clone()   # (n_envs, n_agents)

    for e in range(n_envs):
        if distance_2_target[e, leader_loc] < 0.1:
            flat = _env_agent_to_flat(e, leader_loc, n_agents)
            actions_out[flat, IDX_LINEAR_VEL]  = -1.0
            actions_out[flat, IDX_ANGULAR_VEL] =  0.0
            goal_reached[e] = True

    return actions_out, goal_reached


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def coordinate_multi_robot(
    env:               object,
    states:            torch.Tensor,         # (n_envs * n_agents, 13)
    current_distances: torch.Tensor,         # (n_envs, n_agents, n_agents)
    config:            CoordinationConfig,
    coordinate:        bool = False,
) -> Tuple[torch.Tensor, dict]:
    """
    Apply all coordination rules to n_envs independent environments,
    each containing n_agents robots (one leader + followers).

    Parameters
    ----------
    env               : GS_BaseEnv
    states            : (n_envs * n_agents, 13)
    current_distances : (n_envs, n_agents, n_agents)  diagonal = inf
    config            : CoordinationConfig
    coordinate        : bool — if False, only run the NN policy (no rules)

    Returns
    -------
    actions : (n_envs * n_agents, 2)
    info    : dict  with per-env / per-agent diagnostic tensors
    """
    total = states.shape[0]
    assert total == config.n_envs * config.n_agents, (
        f"states rows ({total}) != n_envs*n_agents ({config.n_envs*config.n_agents})"
    )
    assert current_distances.shape == (config.n_envs, config.n_agents, config.n_agents)

    if coordinate:
        # ── Rule 2: obstacle state pre-processing ────────────────────────────
        # states, obstacle_replaced = apply_obstacle_rule(states, config, env)

        # ── NN policy ────────────────────────────────────────────────────────
        actions = config.process_formation_states_func(
            config.params, config.leader_agent, config.follower_agent, states
        )

        # ── Rule 1: formation maintenance ────────────────────────────────────
        actions, formation_violated = apply_formation_rule(actions, current_distances, config)

        # ── Rule 3: goal reached ──────────────────────────────────────────────
        actions, goal_reached = apply_goal_rule(env, actions, config)

        info = {
            "formation_violated": formation_violated,   # (n_envs,) bool
            # "obstacle_replaced":  obstacle_replaced,    # (n_envs * n_agents,) bool
            "goal_reached":       goal_reached,         # (n_envs,) bool
        }

    else:
        actions = config.process_formation_states_func(
            config.params, config.leader_agent, config.follower_agent, states
        )
        info = {}

    return actions, info