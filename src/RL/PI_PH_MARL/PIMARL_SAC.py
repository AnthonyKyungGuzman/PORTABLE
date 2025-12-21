import genesis as gs
import torch
import numpy as np
import os
from torch.autograd import Variable
from RL.PI_PH_MARL.PIMARL import PIMARL_actor, PIMARL_qvalue, check_nan
from RL.PI_PH_MARL.reinforcement_functions import ReplayBuffer


class PIMARL_SAC():
    def __init__(self, rl_cfg, logger, preprocessor=True, only_actor=False):
        self.rl_cfg = rl_cfg['rl']
        self.rl_cfg['args'] = rl_cfg['args']
        self.logger = logger

        self.nets_path = rl_cfg['rl']['log_dir']+ "/nets"
        os.makedirs(self.nets_path, exist_ok=True)

        self.actor_path = self.nets_path+"/actor_nets"
        os.makedirs(self.actor_path,  exist_ok=True)

        self.q_path = self.nets_path+"/q_nets"
        os.makedirs(self.q_path,  exist_ok=True)

        self.targets_path = self.nets_path+"/q_target_nets"
        os.makedirs(self.targets_path,  exist_ok=True)

        # Use only the actor for evaluation
        self.only_use_actor = only_actor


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

        
        self.current_frame = 0 
        self.started_training = False

        self._continue_training()
        
        # Define losses for logging purposes
        self.loss_policy, self.loss_q_value_1, self.loss_q_value_2, self.alpha = None, None, None, None
        self._eval_mode()
        if self.only_use_actor:
            return

        """ Setup Loss Module """
        self.sac_config = {  # Discount for return computation Default is 0.99
                            "gamma": self.rl_cfg["gamma"],
                            # Initial entropy multiplier. Default is 1.0.
                            "alpha_init": self.rl_cfg["alpha_init"],
                            "alpha_min": torch.Tensor([self.rl_cfg["min_alpha"]]).to(gs.device),
                            "alpha_max": torch.Tensor([self.rl_cfg["max_alpha"]]).to(gs.device),
                            "alpha": torch.Tensor([self.rl_cfg["alpha_init"]]).to(gs.device),
                            "lr_alpha": float(self.rl_cfg["lr_alpha"]),
                            "target_entropy": -self.rl_cfg["n_actions"], #TODO: see why that is
                            # Tau
                            "tau": self.rl_cfg["tau"],
                            # Reward scaling
                            "reward_scaling": self.rl_cfg["reward_scaling"]
                        }
        self.sac_config["alpha"].requires_grad = True

        """ Setup Optimizer """
        self.optimizer_policy = torch.optim.Adam(self.actor_net.parameters(), float(self.rl_cfg['lr']))
        self.optimizer_q_value = torch.optim.Adam(list(self.q_value_net_1.parameters()) + list(self.q_value_net_2.parameters()), float(self.rl_cfg['lr']))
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
        
    def _continue_training(self):
        if self.rl_cfg['args'].continue_training:
            self.load(self.rl_cfg['args'].checkpoint)
            self.collector_config["init_random_frames"] += self.rl_cfg['args'].checkpoint
            self.current_frame = self.rl_cfg['args'].checkpoint

    def _eval_mode(self):
        self.actor_net.eval()
        self.q_value_net_1.eval()
        self.q_value_net_2.eval()

    def _train_mode(self):
        self.actor_net.train()
        self.q_value_net_1.train()
        self.q_value_net_2.train()

    def tick(self):
        self.current_frame += 1
        
    def get_current_frame(self):
        return self.current_frame

    def act(self,states,action_distribution=False):
        # If not enough data in the replay buffer
        if self.current_frame < self.collector_config["init_random_frames"] and not self.only_use_actor and not self.rl_cfg['args'].continue_training:

            actions = (torch.rand(self.exploration_process_noise_config["num_envs"],
                                    self.exploration_process_noise_config["num_agents"],
                                    self.exploration_process_noise_config["action_dim_per_agent"]
                                    ) - 0.5
                        ) * 2.0
        else:
            actions = self.actor_net(states)
            if not action_distribution:
                actions = actions.rsample()
        return actions

    def train(self):
        # Store rewards for checking purposes
        rb_rewards = []
        loss_policy = None
        loss_q_value_1 = None
        loss_q_value_2 = None
        # If it is time to update
        if self.current_frame % self.rl_cfg['frames_per_batch'] == 0 and self.current_frame >= self.collector_config["init_random_frames"]:

            # Networks now train
            self._train_mode()
            if not self.started_training:
                self.logger.info("Started training \U0001F680")
                self.started_training = True

            for iteration in range(self.trainer_config["optim_steps_per_batch"]):

                # Randomly sample a batch of transitions according to the prioritized replay buffer
                b_obs, b_actions, b_rews, b_next_obs, b_dones = self.replay_buffer.sample(self.rl_cfg['batch_size'])
                # check_nan(b_obs, "b_obs_sample")
                # check_nan(b_actions, "b_actions_sample")
                # check_nan(b_rews, "b_rews_sample")
                # check_nan(b_next_obs, "b_next_obs_sample")
                # check_nan(b_dones, "b_dones_sample")
     

                # Compute targets for the Q functions and update Q-functions by one step gradient descent
                loss_q_value_1, loss_q_value_2 = self._train_Q_functions(b_obs,b_actions,b_next_obs,b_rews,b_dones)
                # check_nan(loss_q_value_1, "loss_q_value_1_train")
                # check_nan(loss_q_value_2, "loss_q_value_2_train")

                # Update policy by one step gradient descent
                log_probs, loss_policy = self._train_actor(b_obs)
                # check_nan(log_probs, "log_probs_train")
                # check_nan(loss_policy, "loss_policy_train")

                # Update SAC temperature
                self._train_alpha(log_probs)

                # Update target networks
                self._update_nets()

                # Store rewards
                rb_rewards.append(self.sac_config["reward_scaling"] * b_rews.sum(dim=1).mean())

            # Networks stop to train
            self._eval_mode()
        return rb_rewards, loss_policy, loss_q_value_1, loss_q_value_2

    
    def _update_nets(self):
        for param, target_param in zip(self.q_value_net_1.parameters(), self.q_value_target_net_1.parameters()):
            target_param.data.copy_(self.sac_config["tau"] * param.data + (1 - self.sac_config["tau"]) * target_param.data)

        for param, target_param in zip(self.q_value_net_2.parameters(), self.q_value_target_net_2.parameters()):
            target_param.data.copy_(self.sac_config["tau"] * param.data + (1 - self.sac_config["tau"]) * target_param.data)

    def _train_actor(self, b_obs):
        action_distribution = self.actor_net(b_obs)
        actions = action_distribution.rsample()
        log_probs = action_distribution.log_prob(actions ).sum(dim=-1).sum(dim=-1)
        q_value_1 = self.q_value_net_1(b_obs, actions).flatten()
        q_value_2 = self.q_value_net_2(b_obs, actions).flatten()
        loss_policy = (self.sac_config["alpha"] * log_probs - torch.minimum(q_value_1, q_value_2)).mean()

        # check_nan(actions, "actions_actor")
        # check_nan(log_probs, "log_probs_actor")
        # check_nan(q_value_1, "q_value_1_actor")
        # check_nan(q_value_2, "q_value_2_actor")
        # check_nan(loss_policy, "loss_policy_actor")

        self.optimizer_policy.zero_grad()

        loss_policy.backward()

        if self.trainer_config["clip_grad_norm"]:
            torch.nn.utils.clip_grad_norm_(self.actor_net.parameters(), self.trainer_config["clip_norm"])
        self.optimizer_policy.step()

        return log_probs, loss_policy

    def _train_Q_functions(self,b_obs,b_actions,b_next_obs,b_rews,b_dones ):
        action_distribution = self.actor_net(b_next_obs)
        actions = action_distribution.rsample()
        log_probs = action_distribution.log_prob(actions ).sum(dim=-1).sum(dim=-1)
        q_value_target_1 = self.q_value_target_net_1(b_next_obs, actions).flatten()
        q_value_target_2 = self.q_value_target_net_2(b_next_obs, actions).flatten()

        b_target = self.sac_config["reward_scaling"] * b_rews.sum(dim=1) \
                    + self.sac_config["gamma"] * (1 - b_dones.flatten()) * \
                    (torch.minimum(q_value_target_1, q_value_target_2) - self.sac_config["alpha"] * log_probs)

        # Update Q-functions by one step gradient descent
        q_value_1 = self.q_value_net_1(b_obs, b_actions).flatten()
        q_value_2 = self.q_value_net_2(b_obs, b_actions).flatten()
        loss_q_value_1 = (q_value_1 - b_target).pow(2).mean()
        loss_q_value_2 = (q_value_2 - b_target).pow(2).mean()
        loss_q_value = loss_q_value_1 + loss_q_value_2


        # check_nan(actions, "actions_Q")
        # check_nan(log_probs, "log_probs_Q")
        # check_nan(q_value_target_1, "q_value_target_1_Q")
        # check_nan(q_value_target_2, "q_value_target_2_Q")
        # check_nan(b_target, "b_target_Q")
        # check_nan(q_value_1, "q_value_1_Q")
        # check_nan(q_value_2, "q_value_2_Q")
        # check_nan(loss_q_value_1, "loss_q_value_1_Q")
        # check_nan(loss_q_value_2, "loss_q_value_2_Q")


        self.optimizer_q_value.zero_grad()

        loss_q_value.backward()

        if self.trainer_config["clip_grad_norm"]:
            torch.nn.utils.clip_grad_norm_(self.q_value_net_1.parameters(), self.trainer_config["clip_norm"])
            torch.nn.utils.clip_grad_norm_(self.q_value_net_2.parameters(), self.trainer_config["clip_norm"])

        self.optimizer_q_value.step()

        return loss_q_value_1, loss_q_value_2


    def _train_alpha(self, log_probs):
        log_probs_alpha = Variable(log_probs.data, requires_grad=True)

        alpha_loss = (self.sac_config["alpha"] * (-log_probs_alpha - self.sac_config["target_entropy"])).mean()

        # check_nan(log_probs_alpha, "log_probs_alpha")
        # check_nan(alpha_loss,"alpha_loss_alpha")

        self.optimizer_alpha.zero_grad()

        alpha_loss.backward()

        if self.trainer_config["clip_grad_norm"]:
            torch.nn.utils.clip_grad_norm_(self.sac_config["alpha"], self.trainer_config["clip_norm"])

        self.optimizer_alpha.step()

        if self.sac_config["alpha"] < self.sac_config["alpha_min"]:
            self.sac_config["alpha"] = self.sac_config["alpha_min"]
            self.sac_config["alpha"].requires_grad = True

        if self.sac_config["alpha"] > self.sac_config["alpha_max"]:
            self.sac_config["alpha"] = self.sac_config["alpha_max"]
            self.sac_config["alpha"].requires_grad = True

    def save_model(self):
        # Save model
        torch.save(self.q_value_target_net_1, self.targets_path+'/q_value_target_net_1_'+self.rl_cfg["scenario_name"]+'_'+str(self.rl_cfg['neural_network_name']) +'_model'+'.pth')
        torch.save(self.q_value_target_net_2, self.targets_path+'/q_value_target_net_2_'+self.rl_cfg["scenario_name"]+'_'+str(self.rl_cfg['neural_network_name'] )+'_model'+'.pth')
        torch.save(self.q_value_net_1, self.q_path+'/q_value_net_1_'+self.rl_cfg["scenario_name"]+'_'+str(self.rl_cfg['neural_network_name'] )+'_model'+'.pth')
        torch.save(self.q_value_net_2, self.q_path+'/q_value_net_2_'+self.rl_cfg["scenario_name"]+'_'+str(self.rl_cfg['neural_network_name'] )+'_model'+'.pth')
        torch.save(self.actor_net, self.actor_path+'/actor_net_'+self.rl_cfg["scenario_name"]+'_'+str(self.rl_cfg['neural_network_name'] )+'_model'+'.pth')

    def save(self):
        # Save weights
        torch.save(self.q_value_target_net_1.state_dict(), self.targets_path+'/q_value_target_net_1_'+self.rl_cfg["scenario_name"]+'_'+str(self.current_frame)+'_'+str(self.rl_cfg['neural_network_name'] )+'.pth')
        torch.save(self.q_value_target_net_2.state_dict(), self.targets_path+'/q_value_target_net_2_'+self.rl_cfg["scenario_name"]+'_'+str(self.current_frame)+'_'+str(self.rl_cfg['neural_network_name'] )+'.pth')
        torch.save(self.q_value_net_1.state_dict(), self.q_path+'/q_value_net_1_'+self.rl_cfg["scenario_name"]+'_'+str(self.current_frame)+'_'+str(self.rl_cfg['neural_network_name'] )+'.pth')
        torch.save(self.q_value_net_2.state_dict(), self.q_path+'/q_value_net_2_'+self.rl_cfg["scenario_name"]+'_'+str(self.current_frame)+'_'+str(self.rl_cfg['neural_network_name'] )+'.pth')
        torch.save(self.actor_net.state_dict(), self.actor_path+'/actor_net_'+self.rl_cfg["scenario_name"]+'_'+str(self.current_frame)+'_'+str(self.rl_cfg['neural_network_name'] )+'.pth')

    def _display_metrics(self, rb_rewards, loss_policy, loss_q_value_1, loss_q_value_2):
        if self.current_frame % self.rl_cfg["save_trainer_interval"] == 0 and self.current_frame >= self.collector_config["init_random_frames"]:
            # Display some metrics
            self.logger.info("\n-------------------------------------------\n")
            self.logger.info(f"Training instance {int(self.current_frame / self.rl_cfg['frames_per_batch'])}")
            self.logger.info("")
            self.logger.info(f"Policy Loss after the optimization steps: {loss_policy.item()}")
            self.logger.info(f"Q1 Loss after the optimization steps: {loss_q_value_1.item()}")
            self.logger.info(f"Q2 Loss after the optimization steps: {loss_q_value_2.item()}")
            self.logger.info(f"Reward: {(self.sac_config['reward_scaling'] * rb_rewards[-1]).item()}")
            self.logger.info(f"Alpha: {self.sac_config['alpha'].item()}")
            self.logger.info("\n-------------------------------------------\n")


    def update(self, states, actions, next_states, rews, dones, info ):
        # Update replay buffer with the new experiences
        self.replay_buffer.add(states.detach().cpu().numpy(),
                               actions.detach().cpu().numpy(),
                               rews.detach().cpu().numpy(),
                               next_states.detach().cpu().numpy(),
                               dones.detach().cpu().numpy())

        rb_rewards, loss_policy, loss_q_value_1, loss_q_value_2  = self.train()
        # self._display_metrics(rb_rewards, loss_policy, loss_q_value_1, loss_q_value_2)
        self.loss_policy = loss_policy
        self.loss_q_value_1 = loss_q_value_1
        self.loss_q_value_2 = loss_q_value_2
        self.alpha = self.sac_config['alpha']

    def get_losses(self):
        return self.loss_policy, self.loss_q_value_1, self.loss_q_value_2, self.alpha
        
    def load(self,ckpt):

        # Load NN Model
        targets_1_file_model =self.targets_path+'/q_value_target_net_1_'+self.rl_cfg["scenario_name"]+'_'+str(self.rl_cfg['neural_network_name'] )+'_model'+'.pth'
        targets_2_file_model =self.targets_path+'/q_value_target_net_2_'+self.rl_cfg["scenario_name"]+'_'+str(self.rl_cfg['neural_network_name'] )+'_model'+'.pth'
        q_1_file_model = self.q_path+'/q_value_net_1_'+self.rl_cfg["scenario_name"]+'_'+str(self.rl_cfg['neural_network_name'] )+'_model'+'.pth'
        q_2_file_model = self.q_path+'/q_value_net_2_'+self.rl_cfg["scenario_name"]+'_'+str(self.rl_cfg['neural_network_name'] )+'_model'+'.pth'
        actor_file_model = self.actor_path+'/actor_net_'+self.rl_cfg["scenario_name"]+'_'+str(self.rl_cfg['neural_network_name'] )+'_model'+'.pth'

        self.q_value_net_1 = torch.load(q_1_file_model, map_location=gs.device, weights_only=False)
        self.q_value_net_2 = torch.load(q_2_file_model, map_location=gs.device, weights_only=False)
        self.q_value_target_net_1  = torch.load(targets_1_file_model, map_location=gs.device, weights_only=False)
        self.q_value_target_net_2  = torch.load(targets_2_file_model, map_location=gs.device, weights_only=False)
        self.actor_net = torch.load(actor_file_model, map_location=gs.device, weights_only=False)

        # Load NN weights
        targets_1_file =self.targets_path+'/q_value_target_net_1_'+self.rl_cfg["scenario_name"]+'_'+str(ckpt)+'_'+str(self.rl_cfg['neural_network_name'] )+'.pth'
        targets_2_file =self.targets_path+'/q_value_target_net_2_'+self.rl_cfg["scenario_name"]+'_'+str(ckpt)+'_'+str(self.rl_cfg['neural_network_name'] )+'.pth'
        q_1_file = self.q_path+'/q_value_net_1_'+self.rl_cfg["scenario_name"]+'_'+str(ckpt)+'_'+str(self.rl_cfg['neural_network_name'] )+'.pth'
        q_2_file = self.q_path+'/q_value_net_2_'+self.rl_cfg["scenario_name"]+'_'+str(ckpt)+'_'+str(self.rl_cfg['neural_network_name'] )+'.pth'
        actor_file = self.actor_path+'/actor_net_'+self.rl_cfg["scenario_name"]+'_'+str(ckpt)+'_'+str(self.rl_cfg['neural_network_name'] )+'.pth'

        self.actor_net.load_state_dict(torch.load(actor_file, map_location=gs.device, weights_only=True))
        self.q_value_net_1.load_state_dict(torch.load(q_1_file, map_location=gs.device, weights_only=True))
        self.q_value_net_2.load_state_dict(torch.load(q_2_file, map_location=gs.device, weights_only=True))
        self.q_value_target_net_1.load_state_dict(torch.load(targets_1_file, map_location=gs.device, weights_only=True))
        self.q_value_target_net_2.load_state_dict(torch.load(targets_2_file, map_location=gs.device, weights_only=True))