import genesis as gs
import torch
from PI_PH_MARL.PIMARL import PIMARL_actor, PIMARL_qvalue
from PI_PH_MARL.reinforcement_functions import ReplayBuffer


class PIMARL_manager():
    def __init__(self, rl_cfg, preprocessor=True):
        self.rl_cfg = rl_cfg['rl']

        self.actor_config = {"device": gs.device,
                             "n_agents": self.rl_cfg['n_agents'],
                             "observation_dim_per_agent": self.rl_cfg['n_states'],
                             "action_dim_per_agent": self.rl_cfg['n_actions'],
                             "r_communication": self.rl_cfg['communication_radius'],
                             "batch_size": self.rl_cfg['batch_size'],
                             "num_envs": self.rl_cfg['n_env'],
                             "scenario_name": self.rl_cfg['scenario_name'],
                             "preprocessor": preprocessor
                            #  "ratio": self.rl_cfg['ratio'],  # removed, not needed
                            #  "ratio_eval": args.ratio_eval
                            }
        self.qvalue_config = {  "device": gs.device,
                                "n_agents": self.rl_cfg['n_agents'],
                                "observation_dim_per_agent": self.rl_cfg['n_states'],
                                "action_dim_per_agent": self.rl_cfg['n_actions'],
                                "scenario_name": self.rl_cfg['scenario_name']
                            }
        
        self.actor_net = PIMARL_actor(self.actor_config)
        self.q_value_net_1 = PIMARL_qvalue(self.qvalue_config)
        self.q_value_net_2 = PIMARL_qvalue(self.qvalue_config)
        self.q_value_target_net_1 = PIMARL_qvalue(self.qvalue_config)
        self.q_value_target_net_2 = PIMARL_qvalue(self.qvalue_config)

        q_value_net_1_weights = self.q_value_net_1.state_dict()
        q_value_net_2_weights = self.q_value_net_2.state_dict()

        self.q_value_target_net_1.load_state_dict(q_value_net_1_weights)
        self.q_value_target_net_2.load_state_dict(q_value_net_2_weights)

        """ Setup Collector """
        self.collector_config = {
            # Lower bound of the total number of frames returned by the collector.
            # The iterator will stop once the total number of frames equates or exceeds the
            # total number of frames passed to the collector.
            "total_frames": self.rl_cfg['total_frames'],
            # Time-length of a batch. reset_at_each_iter and frames_per_batch == n_steps_max are
            # equivalent configurations. default: 200
            "frames_per_batch": self.rl_cfg['frames_per_batch'],
            # Number of frames for which the policy is ignored before it is called.
            # This feature is mainly intended to be used in offline/model-based settings,
            # where a batch of random trajectories can be used to initialize training.
            # default=-1 (i.e. no random frames)
            "init_random_frames": self.rl_cfg['init_random_frames'],
            # The device on which the policy will be placed. If it differs from the input
            # policy device, the update_policy_weights_() method should be queried at
            # appropriate times during the training loop to accommodate for the lag between
            # parameter configuration at various times. default = None
            # (i.e. policy is kept on its original device)
            "device": gs.device,
            # Seed to be used for torch and numpy.
            "seed": self.rl_cfg["seed"],
        }

        """ Setup Loss Module """
        self.sac_config = {  # Discount for return computation Default is 0.99
                            "gamma": self.rl_cfg["gamma"],
                            # Initial entropy multiplier. Default is 1.0.
                            "alpha_init": self.rl_cfg["alpha_init"],
                            "alpha_min": torch.Tensor([self.rl_cfg["alpha_min"]]).to(gs.device),
                            "alpha_max": torch.Tensor([self.rl_cfg["alpha_min"]]).to(gs.device),
                            "alpha": torch.Tensor([self.rl_cfg["alpha_init"]]).to(gs.device),
                            "lr_alpha": self.rl_cfg["lr_alpha"],
                            "target_entropy": -self.rl_cfg["n_actions"], #TODO: see why that is
                            # Tau
                            "tau": self.rl_cfg["tau"],
                            # Reward scaling
                            "reward_scaling": self.rl_cfg["reward_scaling"]
                        }
        self.sac_config["alpha"].requires_grad = True

        """ Setup Optimizer """
        self.optimizer_policy = torch.optim.Adam(self.actor_net.parameters(), self.rl_cfg['lr'])
        self.optimizer_q_value = torch.optim.Adam(list(self.q_value_net_1.parameters()) + list(self.q_value_net_2.parameters()), self.rl_cfg['lr'])
        self.optimizer_alpha = torch.optim.Adam([self.sac_config["alpha"]], self.sac_config["lr_alpha"])

        """ Setup Replay Buffer """
        self.replay_buffer = ReplayBuffer( self.rl_cfg['n_states'] * self.rl_cfg['n_agents'],
                                           self.rl_cfg['n_actions'] * self.rl_cfg['n_agents'],
                                           self.rl_cfg['n_env'],
                                           self.rl_cfg['n_agents'],
                                           self.rl_cfg['max_size'],
                                           gs.device
                                        )

        """ Setup explorer """
        self.exploration_process_noise_config = {   "num_envs": self.rl_cfg['n_env'],
                                                    "num_agents": self.rl_cfg['n_agents'],
                                                    "action_dim_per_agent": self.rl_cfg['n_actions']
                                                }

        """ Setup Trainer """
        self.trainer_config = { # Total number of frames to be collected during training. ~1M is reasonable
                                "total_frames": self.rl_cfg["total_frames"],
                                #  Number of optimization steps per collection of data. A trainer works as follows: a main loop
                                #  collects batches of data (epoch loop), and a sub-loop (training loop) performs model updates
                                #  in between two collections of data. Default is 500
                                "optim_steps_per_batch": self.rl_cfg["optim_steps_per_batch"],
                                # If True, the gradients will be clipped based on the total norm of the model parameters.
                                # If False, all the partial derivatives will be clamped to (-clip_norm, clip_norm).
                                # Default is True.
                                "clip_grad_norm": self.rl_cfg["clip_grad_norm"],
                                # Value to be used for clipping gradients. Default is 100.0.
                                "clip_norm": self.rl_cfg["clip_norm"],
                                # If True, a progress bar will be displayed using tqdm. If tqdm is not installed,
                                # this option won’t have any effect. Default is True
                                "progress_bar": True, #TODO: might need to remove, doing nothing
                                # Seed to be used for the collector, pytorch and numpy. Default is 42.
                                "seed": self.rl_cfg["seed"],
                                # How often the trainer should be saved to disk. Default is 10000.
                                "save_trainer_interval": self.rl_cfg["save_trainer_interval"]
                            }