
import os
from types import SimpleNamespace as SN
import torch
import torch.nn.functional as F
import numpy as np

from lib.registry import AGENT_REGISTRY
from lib.constants import ROCKET_STR

from RL.SAC.models import ActorNetwork, CriticNetwork
from RL.SAC.rl_utils import ReplayBuffer, GumbelSoftmax

@AGENT_REGISTRY.register("SAC")
class SAC():
    '''
    Soft Actor-Critic (SAC)
    Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor,
    This implementation borrows code from the implementation (https://github.com/kengz/SLM-Lab/blob/master/slm_lab/agent/algorithm/sac.py)
    '''
    def __init__(self, params, logger, clock, mode='train' ):
        self.params = params

        self.logger = logger
        self.clock = clock

        self.paths = SN()
        self.paths.algorithm =  params.paths.rl_algorithm + "/" + params.rl_params.algorithm
        os.makedirs(self.paths.algorithm , exist_ok=True)

        self.paths.nets = self.paths.algorithm + "/nets"
        os.makedirs(self.paths.nets, exist_ok=True)

        self.paths.actor = self.paths.nets + "/actor_nets"
        os.makedirs(self.paths.actor,  exist_ok=True)

        self.paths.q = self.paths.nets+"/q_nets"
        os.makedirs(self.paths.q,  exist_ok=True)

        self.paths.q_target = self.paths.nets+"/q_target_nets"
        os.makedirs(self.paths.q_target,  exist_ok=True)

        # In training mode or eval mode
        self.mode = mode

        self.actor_config = {"device": params.device,
                             "n_agents": params.rl_params.n_agents,
                             "observation_dim_per_agent": params.rl_params.n_states,
                             "action_dim_per_agent": params.rl_params.n_actions,
                             "batch_size": params.rl_params.batch_size,
                             "num_envs": params.rl_params.n_env,
                             "actor_hidden_layers": params.rl_params.actor_hidden_layers,
                             "is_discrete": params.rl_params.is_discrete
                            }
    

        self.critic_config = {"device": params.device,
                              "observation_dim_per_agent": params.rl_params.n_states,
                              "action_dim_per_agent": params.rl_params.n_actions,
                              "critic_hidden_layers": params.rl_params.critic_hidden_layers,
                              "is_discrete": params.rl_params.is_discrete
                             }


        self.actor = ActorNetwork(self.actor_config["observation_dim_per_agent"], 
                                  self.actor_config["action_dim_per_agent"],
                                  self.actor_config["actor_hidden_layers"],
                                  self.actor_config["device"],
                                  self.actor_config["is_discrete"],
                                  )
        
        self.critic_q1 = CriticNetwork(self.critic_config["observation_dim_per_agent"], 
                                      self.critic_config["action_dim_per_agent"],
                                      self.critic_config["critic_hidden_layers"],
                                      self.critic_config["device"],
                                      self.critic_config["is_discrete"])

        self.critic_q2 = CriticNetwork(self.critic_config["observation_dim_per_agent"], 
                                      self.critic_config["action_dim_per_agent"],
                                      self.critic_config["critic_hidden_layers"],
                                      self.critic_config["device"],
                                      self.critic_config["is_discrete"])
        
        self.critic_target_q1 = CriticNetwork(self.critic_config["observation_dim_per_agent"], 
                                             self.critic_config["action_dim_per_agent"],
                                             self.critic_config["critic_hidden_layers"],
                                             self.critic_config["device"],
                                             self.critic_config["is_discrete"])
        
        self.critic_target_q2 = CriticNetwork(self.critic_config["observation_dim_per_agent"], 
                                             self.critic_config["action_dim_per_agent"],
                                             self.critic_config["critic_hidden_layers"],
                                             self.critic_config["device"],
                                             self.critic_config["is_discrete"])
        
        self.critic_target_q1.load_state_dict(self.critic_q1.state_dict())
        self.critic_target_q2.load_state_dict(self.critic_q2.state_dict())

        self.optimizer_actor = torch.optim.Adam(self.actor.parameters(), float(self.params.rl_params.lr))
        self.optimizer_critic_q1 = torch.optim.Adam(self.critic_q1.parameters(), float(self.params.rl_params.lr))
        self.optimizer_critic_q2 = torch.optim.Adam(self.critic_q2.parameters(), float(self.params.rl_params.lr))

        """ Setup Collector """
        self.collector_config = {
            # Time-length of a batch. reset_at_each_iter and frames_per_batch == n_steps_max are
            # equivalent configurations.
            "frames_per_batch": params.rl_params.frames_per_batch,
            # Number of frames for which the policy is ignored before it is called.
            # This feature is mainly intended to be used in offline/model-based settings,
            # where a batch of random trajectories can be used to initialize training.
            # default=-1 (i.e. no random frames)
            "init_random_frames": params.rl_params.init_random_frames,
            # The device on which the policy will be placed. If it differs from the input
            # policy device, the update_policy_weights_() method should be queried at
            # appropriate times during the training loop to accommodate for the lag between
            # parameter configuration at various times. default = None
            # (i.e. policy is kept on its original device)
            "device": params.device
            }
        
        self.started_training = False

        self._continue_training()
        
        # Define losses for logging purposes
        self.loss_policy, self.loss_q_value_1, self.loss_q_value_2, self.alpha, self.train_returns = None, None, None, None, None
        self._eval_mode()
        if self.mode == 'eval':
            return
        

        self.sac_config = {"gamma": float(params.rl_params.gamma),
                    "tau": float(params.rl_params.tau),
                    "alpha": self.alpha,
                    "lr": float(params.rl_params.lr),
                    "lr_alpha": float(params.rl_params.lr_alpha),
                    "min_alpha": float(params.rl_params.min_alpha), 
                    "max_alpha": float(params.rl_params.max_alpha),
                    "alpha_init": float(params.rl_params.alpha_init)
                    }

        # temperature variable to be learned, and its target entropy
        # self.log_alpha = torch.tensor(self.sac_config["alpha_init"], requires_grad=True, device=self.actor.device)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.actor.device)
        self.alpha = self.log_alpha.detach().exp()
        if self.params.rl_params.is_discrete:
            self.target_entropy = - self.actor_config["action_dim_per_agent"]
        else:
            self.target_entropy = - np.prod(self.actor_config["action_dim_per_agent"])


       
        
        self.optimizer_alpha = torch.optim.Adam([self.log_alpha], self.sac_config["lr_alpha"])

        """ Setup Replay Buffer """
        self.replay_buffer = ReplayBuffer( self.params.rl_params.n_states * self.params.rl_params.n_agents,
                                           self.params.rl_params.n_actions* self.params.rl_params.n_agents,
                                           self.params.rl_params.n_env,
                                           self.params.rl_params.n_agents,
                                           self.params.rl_params.max_size,
                                           self.params.device
                                        )

        """ Setup explorer """
        self.exploration_process_noise_config = {   "num_envs": self.params.rl_params.n_env,
                                                    "num_agents": self.params.rl_params.n_agents,
                                                    "action_dim_per_agent": self.params.rl_params.n_actions
                                                }

        """ Setup Trainer """
        self.trainer_config = { #  Number of optimization steps per collection of data. A trainer works as follows: a main loop
                                #  collects batches of data (epoch loop), and a sub-loop (training loop) performs model updates
                                #  in between two collections of data. Default is 500
                                "optim_steps_per_batch": self.params.rl_params.optim_steps_per_batch,
                                # If True, the gradients will be clipped based on the total norm of the model parameters.
                                # If False, all the partial derivatives will be clamped to (-clip_norm, clip_norm).
                                # Default is True.
                                "clip_grad_norm": self.params.rl_params.clip_grad_norm,
                                # Value to be used for clipping gradients. Default is 100.0.
                                "clip_norm": self.params.rl_params.clip_norm,
                                # How often the trainer should be saved to disk. Default is 10000.
                                "save_trainer_interval": self.params.rl_params.save_trainer_interval
                            }
        self.save_model()

        #if eval or continue_training #load weights and setup to device

    def _continue_training(self):
        if self.params.continue_training:
            self.load(self.params.checkpoint)
            self.collector_config["init_random_frames"] += self.params.checkpoint

    def update_optim_steps_per_batch_param(self):#TODO: add as a parameter in yaml file
        if self.trainer_config["optim_steps_per_batch"] > 10:
            self.trainer_config["optim_steps_per_batch"] -=1
            self.logger.info(f"Steps per batch: {self.trainer_config["optim_steps_per_batch"] }")

        if self.clock.get('frame') >= 200000:
            self.trainer_config["optim_steps_per_batch"] = 1
            self.logger.info(f"Steps per batch: {self.trainer_config["optim_steps_per_batch"] }")
        
    
    def _eval_mode(self):
        self.actor.eval()
        self.critic_q1.eval()
        self.critic_q2.eval()

    def _train_mode(self):
        self.actor.train()
        self.critic_q1.train()
        self.critic_q2.train()


    def get_nets(self):
        nets_list = [self.critic_target_q1,
                     self.critic_target_q2,
                     self.critic_q1,
                     self.critic_q2,
                     self.actor]

        return nets_list


    def save_model(self):
        # Save model
        torch.save(self.critic_target_q1, self.paths.q_target+'/q_value_target_net_1_model.pth')
        torch.save(self.critic_target_q2, self.paths.q_target+'/q_value_target_net_2_model.pth')
        torch.save(self.critic_q1, self.paths.q+'/q_value_net_1_model.pth')
        torch.save(self.critic_q2, self.paths.q+'/q_value_net_2_model.pth')
        torch.save(self.actor, self.paths.actor+'/actor_net_model.pth')

    
    def save(self):
        # Save weights
        torch.save(self.critic_target_q1.state_dict(), self.paths.q_target+'/q_value_target_net_1_'+str(self.clock.get('frame'))+'.pth')
        torch.save(self.critic_target_q2.state_dict(), self.paths.q_target+'/q_value_target_net_2_'+str(self.clock.get('frame'))+'.pth')
        torch.save(self.critic_q1.state_dict(), self.paths.q+'/q_value_net_1_'+str(self.clock.get('frame'))+'.pth')
        torch.save(self.critic_q2.state_dict(), self.paths.q+'/q_value_net_2_'+str(self.clock.get('frame'))+'.pth')
        torch.save(self.actor.state_dict(), self.paths.actor+'/actor_net_'+str(self.clock.get('frame'))+'.pth')

    def get_losses(self):
        losses_dict = {'Policy Loss': self.loss_policy.item(),
                       'Q1 Loss': self.loss_q_value_1.item(),
                       'Q2 Loss': self.loss_q_value_2.item(),
                       'Train Return': self.train_returns.item(), 
                       'Alpha': self.alpha.item()}
        return losses_dict
    
    def load(self,ckpt):

        # Load NN Model
        targets_1_file_model = self.paths.q_target + '/q_value_target_net_1_model.pth'
        targets_2_file_model = self.paths.q_target + '/q_value_target_net_2_model.pth'
        q_1_file_model = self.paths.q + '/q_value_net_1_model.pth'
        q_2_file_model = self.paths.q + '/q_value_net_2_model.pth'
        actor_file_model = self.paths.actor + '/actor_net_model.pth'

        self.critic_q1 = torch.load(q_1_file_model, map_location=self.params.device, weights_only=False)
        self.critic_q2 = torch.load(q_2_file_model, map_location=self.params.device, weights_only=False)
        self.critic_target_q1 = torch.load(targets_1_file_model, map_location=self.params.device, weights_only=False)
        self.critic_target_q2 = torch.load(targets_2_file_model, map_location=self.params.device, weights_only=False)
        self.actor = torch.load(actor_file_model, map_location=self.params.device, weights_only=False)

        # Load NN weights
        targets_1_file = self.paths.q_target+'/q_value_target_net_1_'+str(ckpt)+'.pth'
        targets_2_file = self.paths.q_target+'/q_value_target_net_2_'+str(ckpt)+'.pth'
        q_1_file = self.paths.q+'/q_value_net_1_'+str(ckpt)+'.pth'
        q_2_file = self.paths.q+'/q_value_net_2_'+str(ckpt)+'.pth'
        actor_file = self.paths.actor+'/actor_net_'+str(ckpt)+'.pth'

        self.actor.load_state_dict(torch.load(actor_file, map_location=self.params.device, weights_only=True))
        self.critic_q1.load_state_dict(torch.load(q_1_file, map_location=self.params.device, weights_only=True))
        self.critic_q2.load_state_dict(torch.load(q_2_file, map_location=self.params.device, weights_only=True))
        self.critic_target_q1.load_state_dict(torch.load(targets_1_file, map_location=self.params.device, weights_only=True))
        self.critic_target_q2.load_state_dict(torch.load(targets_2_file, map_location=self.params.device, weights_only=True))
        self.logger.info(f"Loaded SAC agent from checkpoint {ckpt}")

        self._nets_to_device()

    
    def _nets_to_device(self):
        self.actor.model.to(self.params.device)
        self.critic_q1.q_net.to(self.params.device)
        self.critic_q2.q_net.to(self.params.device)
        self.critic_target_q1.q_net.to(self.params.device)
        self.critic_target_q2.q_net.to(self.params.device)

    
    def _update_nets(self, net, target_net):
        for param, target_param in zip(net.parameters(), target_net.parameters()):
            target_param.data.copy_(self.sac_config["tau"] * param.data + (1 - self.sac_config["tau"]) * target_param.data)



    def update(self, states, actions, next_states, rews, dones, info ):
        # Update replay buffer with the new experiences
        self.replay_buffer.add(states.detach().cpu().numpy(),
                               actions.detach().cpu().numpy(),
                               rews.detach().cpu().numpy(),
                               next_states.detach().cpu().numpy(),
                               dones.detach().cpu().numpy())

        rb_rewards, loss_policy, loss_q_value_1, loss_q_value_2  = self.train()
        self.loss_policy = loss_policy
        self.loss_q_value_1 = loss_q_value_1
        self.loss_q_value_2 = loss_q_value_2
        # self.alpha # updated in _train_alpha
        self.train_returns = rb_rewards[-1] if self.started_training else None
        # if self.started_training:
        #     self.update_optim_steps_per_batch_param()

    
    def train(self):
        # Store rewards for checking purposes
        rb_rewards = []
        loss_policy = None
        loss_q_value_1 = None
        loss_q_value_2 = None
        # If it is time to update
        if self.clock.get('frame') % self.params.rl_params.frames_per_batch == 0 and self.clock.get('frame') >= self.collector_config["init_random_frames"]:

            # Networks now train
            self._train_mode()
            if not self.started_training:
                self.logger.info(f"Started training {ROCKET_STR}")
                self.started_training = True

            for iteration in range(self.trainer_config["optim_steps_per_batch"]):

                # Randomly sample a batch of transitions according to the prioritized replay buffer
                b_obs, b_actions, b_rews, b_next_obs, b_dones = self.replay_buffer.sample(self.params.rl_params.batch_size)
     
                # Compute targets for the Q functions and update Q-functions by one step gradient descent
                loss_q_value_1, loss_q_value_2 = self._train_Q_functions(b_obs,b_actions,b_next_obs,b_rews,b_dones)

                # Update policy by one step gradient descent
                log_probs, loss_policy = self._train_actor(b_obs)

                # Update SAC temperature
                self._train_alpha(log_probs)

                # Update target networks
                self._update_nets(self.critic_q1, self.critic_target_q1)
                self._update_nets(self.critic_q2, self.critic_target_q2)

                # Store rewards
                rb_rewards.append(b_rews.sum(dim=1).mean())

            # Networks stop to train
            self._eval_mode()
        return rb_rewards, loss_policy, loss_q_value_1, loss_q_value_2
    

    def calc_log_prob_action(self, action_pd, reparam=False):
        '''Calculate log_probs and actions with option to reparametrize '''
        samples = action_pd.rsample() if reparam else action_pd.sample()
        if self.params.rl_params.is_discrete:  # this is straightforward using GumbelSoftmax
            actions = samples
            log_probs = action_pd.log_prob(actions)
        else:
            mus = samples
            actions = torch.tanh(mus)
            if actions.dim() == 1:  # handle shape consistency for single actions
                actions = actions.unsqueeze(dim=-1)
            log_probs = action_pd.log_prob(mus)
            # Handle different input shapes
            if log_probs.dim() > 1:
                # If log_prob returns per-dimension probabilities, sum across action dimensions
                # Shape: (batch_size, n_actions) → (batch_size,)
                log_probs = log_probs.sum(dim=-1)
            
            # Subtract the log determinant of the Jacobian (tanh correction)
            # Sum across action dimensions
            # paper Appendix C. Enforcing Action Bounds for continuous actions

            tanh_correction = torch.log(1 - actions.pow(2) + 1e-6).sum(dim=-1)
            log_probs = log_probs - tanh_correction
            
        return log_probs, actions

        #     log_probs = (action_pd.log_prob(mus) - torch.log(1 - actions.pow(2) + 1e-6).sum(1))
        # return log_probs, actions

    def _train_alpha(self, log_probs):
        alpha_loss = - (self.log_alpha * (log_probs.detach() + self.target_entropy)).mean()

        self.optimizer_alpha.zero_grad()
        alpha_loss.backward()

        if self.trainer_config["clip_grad_norm"]:
            torch.nn.utils.clip_grad_norm_(self.log_alpha, self.trainer_config["clip_norm"])
        self.optimizer_alpha.step()

        self.alpha = self.log_alpha.detach().exp()

        # if self.alpha < self.sac_config["min_alpha"]:
        #     self.alpha = torch.tensor(self.sac_config["min_alpha"], device=self.params.device)
        #     self.log_alpha = torch.log(self.alpha).detach()
        #     self.log_alpha.requires_grad = True

        # if self.alpha > self.sac_config["max_alpha"]:
        #     self.alpha = torch.tensor(self.sac_config["max_alpha"], device=self.params.device)
        #     self.log_alpha = torch.log(self.alpha).detach()
        #     self.log_alpha.requires_grad = True
    
    def _train_actor(self, states):
        pdparams = self.actor(states)
        log_probs = None
        if self.params.rl_params.is_discrete:
            logits = pdparams
            dist = GumbelSoftmax(logits=logits, temperature=1)
            # dist = F.gumbel_softmax(actions_pred, temperature=1)
            log_probs, actions = self.calc_log_prob_action(dist, reparam=True)
            log_probs = log_probs.unsqueeze(-1)
        else:
            # action_pred: mean and std
            mu, log_std = pdparams
            log_std = torch.clamp(log_std, min=-20, max=2)
            std = log_std.exp()
            dist = torch.distributions.Normal(mu, std)
            log_probs, actions = self.calc_log_prob_action(dist, reparam=True)
            log_probs = log_probs.unsqueeze(-1) # keep shape consistency

        q1_values = self.critic_q1(states, actions)
        q2_values = self.critic_q2(states, actions)
        min_q_values = torch.min(q1_values, q2_values)

        loss_policy = (self.alpha * log_probs - min_q_values).mean()

        self.optimizer_actor.zero_grad()
        loss_policy.backward()

        if self.trainer_config["clip_grad_norm"]:
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.trainer_config["clip_norm"])

        self.optimizer_actor.step()

        return log_probs, loss_policy
    
    def _train_Q_functions(self, states, actions, next_states, rewards, dones):
        with torch.no_grad():
            # Compute the target Q value
            next_pdparams = self.actor(next_states)
            log_probs_next = None
            if self.params.rl_params.is_discrete:
                next_logits = next_pdparams
                dist = GumbelSoftmax(logits=next_logits, temperature=1)
                # dist = F.gumbel_softmax(next_actions_pred, tau=1)
                log_probs_next, next_actions = self.calc_log_prob_action(dist)
                log_probs_next = log_probs_next.unsqueeze(-1)
                next_actions = F.one_hot(next_actions.long(), self.actor_config["action_dim_per_agent"]).float().squeeze(1)
            else:
                next_mu, next_log_std = next_pdparams
                next_log_std = torch.clamp(next_log_std, min=-20, max=2)
                next_std = next_log_std.exp()
                dist = torch.distributions.Normal(next_mu, next_std)
                log_probs_next, next_actions = self.calc_log_prob_action(dist)
                log_probs_next = log_probs_next.unsqueeze(-1) # keep shape consistency

            target_q1_values = self.critic_target_q1(next_states, next_actions)
            target_q2_values = self.critic_target_q2(next_states, next_actions)

            target_min_q_values = torch.min(target_q1_values, target_q2_values) - self.alpha * log_probs_next 

            q_targets = rewards + (1 - dones) * self.sac_config["gamma"] * target_min_q_values

        # Get current Q estimates
        current_q1_values = self.critic_q1(states, actions)
        current_q2_values = self.critic_q2(states, actions)

        # Compute Q-function loss
        loss_q_value_1 = F.mse_loss(current_q1_values, q_targets)
        loss_q_value_2 = F.mse_loss(current_q2_values, q_targets)

        # Optimize the Q functions
        self.optimizer_critic_q1.zero_grad()
        loss_q_value_1.backward()
        if self.trainer_config["clip_grad_norm"]:
            torch.nn.utils.clip_grad_norm_(self.critic_q1.parameters(), self.trainer_config["clip_norm"])
        self.optimizer_critic_q1.step()

        self.optimizer_critic_q2.zero_grad()
        loss_q_value_2.backward()
        if self.trainer_config["clip_grad_norm"]:
            torch.nn.utils.clip_grad_norm_(self.critic_q2.parameters(), self.trainer_config["clip_norm"])
        self.optimizer_critic_q2.step()

        return loss_q_value_1, loss_q_value_2
    
    def act(self, states, training=True):
        self._eval_mode()
        with torch.no_grad():
            if self.clock.get('frame') < self.collector_config["init_random_frames"] and self.mode == 'train' and not self.params.continue_training:
                # Sample random actions
                if self.params.rl_params.is_discrete:
                    actions = torch.zeros((states.shape[0], self.actor_config["action_dim_per_agent"]), device=self.params.device)
                    random_actions = torch.randint(0, self.actor_config["action_dim_per_agent"], (states.shape[0], 1), device=self.params.device)
                    actions.scatter_(1, random_actions, 1.0)
                else:
                    action_dim = self.actor_config["action_dim_per_agent"]
                    n_agents = self.actor_config["n_agents"]
                    # actions = torch.rand((states.shape[0], n_agents, action_dim), device=self.params.device) * 2 - 1  # Assuming action space is [-1, 1]
                    actions = torch.rand((states.shape[0], action_dim), device=self.params.device) * 2 - 1  # Assuming action space is [-1, 1]

            else:
                pdparams = self.actor(states)
                if self.params.rl_params.is_discrete:
                    logits = pdparams
                    if training:
                        dist = GumbelSoftmax(logits=logits, temperature=1)
                        # dist = F.gumbel_softmax(actions_pred, tau=1)
                        actions = dist.sample()
                        actions = F.one_hot(actions.long(), self.actor_config["action_dim_per_agent"]).float()
                    else:
                        indices = logits.argmax(dim=-1)
                        actions = F.one_hot(indices, num_classes=self.actor_config["action_dim_per_agent"]).float()
                else:
                    mu, log_std = pdparams
                    log_std = torch.clamp(log_std, min=-20, max=2)
                    std = log_std.exp()
                    dist = torch.distributions.Normal(mu, std)
                    if training:
                        actions = torch.tanh(dist.sample())
                    else:
                        actions = torch.tanh(dist.mean) # Use mean action for evaluation
        self._train_mode()
        return actions