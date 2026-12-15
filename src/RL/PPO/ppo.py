# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# This implementation borrows code from the implementation (https://github.com/leggedrobotics/rsl_rl/tree/main) 


from __future__ import annotations

import torch
import torch.nn as nn
import os
from types import SimpleNamespace as SN
from torch.distributions import Normal

from RL.PPO.models import ActorNetwork, CriticNetwork
from RL.PPO.rl_utils import RolloutStorage
from lib.registry import AGENT_REGISTRY

@AGENT_REGISTRY.register("PPO")
class PPO:
    "This implementation borrows code from the implementation (https://github.com/leggedrobotics/rsl_rl/tree/main)"

    """Proximal Policy Optimization algorithm (https://arxiv.org/abs/1707.06347)."""

    def __init__(self, params, logger, clock, mode='train', n_agents=1):
        # n_agents is accepted for interface parity with MAPPO (train.py passes it); PPO derives
        # the number of agents it trains from rl_params.has_rl_leader / rl_params.n_agents.

        self.params = params
        self.device = params.device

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

        self.paths.optimizers = self.paths.nets+"/optimizers"
        os.makedirs(self.paths.optimizers,  exist_ok=True)

        # In training mode or eval mode
        self.mode = mode
  
        # PPO components
        self.actor = ActorNetwork(params.rl_params.n_states, 
                                  params.rl_params.n_actions,
                                  params.rl_params.actor_hidden_layers,
                                  self.device,
                                  params.rl_params.is_discrete,
                                  )
        self.critic = CriticNetwork(params.rl_params.n_states, 
                                    params.rl_params.n_actions,
                                    params.rl_params.critic_hidden_layers,
                                    self.device,
                                    params.rl_params.is_discrete)
        
        self.learning_rate          = float(self.params.rl_params.lr)

        self.optimizer_actor = torch.optim.Adam(self.actor.parameters(), self.learning_rate)
        self.optimizer_critic = torch.optim.Adam(self.critic.parameters(), self.learning_rate)
        
        # Add storage
        n_agents = params.rl_params.n_agents - 1 if params.rl_params.has_rl_leader else params.rl_params.n_agents 
        self.storage = RolloutStorage(params.rl_params.n_env*n_agents,
                                      params.rl_params.max_steps_per_episode,
                                      params.rl_params.n_states,
                                      params.rl_params.n_actions,
                                      self.device)
        self.transition = RolloutStorage.Transition()


        # PPO parameters
        self.clip_param             = self.params.rl_params.clip_param
        self.num_learning_epochs    = self.params.rl_params.num_learning_epochs
        self.num_mini_batches       = self.params.rl_params.num_mini_batches
        self.value_loss_coef        = self.params.rl_params.value_loss_coef
        self.entropy_coef           = self.params.rl_params.entropy_coef
        self.gamma                  = self.params.rl_params.gamma
        self.lam                    = self.params.rl_params.lam
        self.max_grad_norm          = self.params.rl_params.max_grad_norm
        self.use_clipped_value_loss = self.params.rl_params.use_clipped_value_loss
        self.desired_kl             = self.params.rl_params.desired_kl
        self.schedule               = self.params.rl_params.schedule
        
        self.clip_grad_norm = self.params.rl_params.clip_grad_norm

        self.std = nn.Parameter(self.params.rl_params.init_noise_std * torch.ones(params.rl_params.n_actions, device=self.device))

        # Disable args validation for speedup
        Normal.set_default_validate_args(False)
        
        self.loss_dict = None

        self._eval_or_continue_training()

        self.save_model()

    def _eval_or_continue_training(self):
        if self.params.continue_training:
            self.load(self.params.checkpoint)
        
        if self.mode == 'eval':
            self.eval_mode()
            self.load(self.params.checkpoint)

    def eval_mode(self):
        self.actor.eval()
        self.critic.eval()

    def train_mode(self):
        self.actor.train()
        self.critic.train()

    def get_nets(self):
        nets_list = [self.critic,
                     self.actor]
        return nets_list

    def save_model(self):
        # Save model
        if self.mode == 'train':
            torch.save(self.critic, self.paths.q +'/q_value_model.pth')
            torch.save(self.actor, self.paths.actor+'/actor_net_model.pth')
            torch.save(self.optimizer_actor, self.paths.optimizers+'/actor_net_optimizer.pth')
            torch.save(self.optimizer_critic, self.paths.optimizers+'/critic_net_optimizer.pth')

    def save(self):
        # Save weights
        if self.mode == 'train':
            torch.save(self.critic.state_dict(), self.paths.q+'/q_value_net_'+str(self.clock.get('frame'))+'.pth')
            torch.save(self.actor.state_dict(), self.paths.actor+'/actor_net_'+str(self.clock.get('frame'))+'.pth')
            torch.save(self.optimizer_actor.state_dict(), self.paths.optimizers+'/actor_net_optimizer_'+str(self.clock.get('frame'))+'.pth')
            torch.save(self.optimizer_critic.state_dict(), self.paths.optimizers+'/critic_net_optimizer_'+str(self.clock.get('frame'))+'.pth')
    
    def get_losses(self):
        if self.loss_dict is not None:
            return self.loss_dict
        else:
            return {}
    
    def load(self,ckpt):

        # Load NN Model
        q_file_model = self.paths.q + '/q_value_model.pth'
        actor_file_model = self.paths.actor + '/actor_net_model.pth'
        optimizer_actor_file_model = self.paths.optimizers + '/actor_net_optimizer.pth'
        optimizer_critic_file_model = self.paths.optimizers + '/critic_net_optimizer.pth'

        self.critic = torch.load(q_file_model, map_location=self.device, weights_only=False)
        self.actor = torch.load(actor_file_model, map_location=self.device, weights_only=False)
        self.optimizer_actor = torch.load(optimizer_actor_file_model, map_location=self.device, weights_only=False)
        self.optimizer_critic = torch.load(optimizer_critic_file_model, map_location=self.device, weights_only=False)

        # Load NN weights
        q_file = self.paths.q+'/q_value_net_'+str(ckpt)+'.pth'
        actor_file = self.paths.actor+'/actor_net_'+str(ckpt)+'.pth'
        optimizer_actor_file = self.paths.optimizers+'/actor_net_optimizer_'+str(ckpt)+'.pth'
        optimizer_critic_file = self.paths.optimizers+'/critic_net_optimizer_'+str(ckpt)+'.pth'

        self.actor.load_state_dict(torch.load(actor_file, map_location=self.device, weights_only=True))
        self.critic.load_state_dict(torch.load(q_file, map_location=self.device, weights_only=True))
        self.optimizer_actor.load_state_dict(torch.load(optimizer_actor_file, map_location=self.device, weights_only=True))
        self.optimizer_critic.load_state_dict(torch.load(optimizer_critic_file, map_location=self.device, weights_only=True))

        self.logger.info(f"Loaded PPO agent from checkpoint {ckpt}")

        self._nets_to_device()
        self._optimizer_to_device(self.optimizer_actor, self.device)
        self._optimizer_to_device(self.optimizer_critic, self.device)

    
    def _nets_to_device(self):
        self.actor.model.to(self.device)
        if self.actor.is_discrete:
            self.actor.logits.to(self.device)
        else:
            self.actor.mu.to(self.device)
        self.critic.q_net.to(self.device)

    def _optimizer_to_device(self, optimizer, device):
        for state in optimizer.state.values():
            for k, v in state.items():
                if torch.is_tensor(v):
                    state[k] = v.to(device)


    def act(self, obs: TensorDict, training=True) -> torch.Tensor:

        # Compute the actions and values
        mu = self.actor(obs).detach()
        dist = Normal(mu, self.std.expand_as(mu))
        self.transition.actions = dist.sample().detach() #type: ignore
        self.transition.values = self.critic(obs).detach()
        self.transition.actions_log_prob = (dist.log_prob(self.transition.actions) - torch.log(1 - torch.tanh(self.transition.actions).pow(2) + 1e-6)).sum(dim=-1) #dist.log_prob(self.transition.actions).sum(dim=-1).detach()
        self.transition.action_mean = torch.tanh(dist.mean).detach()
        self.transition.action_sigma = dist.stddev.detach()
        # Record observations before env.step()
        self.transition.observations = obs

        if not training:
            return  torch.tanh(dist.mean)  # type: ignore
        else:
            return torch.tanh(self.transition.actions)  # type: ignore     


    def process_env_step(self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: SN)-> None:
        # Record the rewards and dones
        # Note: We clone here because later on we bootstrap the rewards based on timeouts
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones

        # Bootstrapping on time outs
        if hasattr(extras, 'times_out') : 
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * extras.times_out.unsqueeze(1).to(self.device),  # type: ignore
                1,
            )

        # Record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()

    def compute_returns(self, obs: TensorDict) -> None:
        st = self.storage
        # Compute value for the last step
        last_values = self.critic(obs).detach()
        # Compute returns and advantages
        advantage = 0
        for step in reversed(range(st.num_transitions_per_env)):
            # If we are at the last step, bootstrap the return value
            next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
            # 1 if we are not in a terminal state, 0 otherwise
            next_is_not_terminal = 1.0 - st.dones[step].float()
            # TD error: r_t + gamma * V(s_{t+1}) - V(s_t)
            delta = st.rewards[step] + next_is_not_terminal * self.gamma * next_values - st.values[step]
            # Advantage: A(s_t, a_t) = delta_t + gamma * lambda * A(s_{t+1}, a_{t+1})
            advantage = delta + next_is_not_terminal * self.gamma * self.lam * advantage
            # Return: R_t = A(s_t, a_t) + V(s_t)
            st.returns[step] = advantage + st.values[step]
        # Compute the advantages
        st.advantages = st.returns - st.values
        # Normalize the advantages
        st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-8)

    def update(self) -> dict[str, float]:
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0

        # Get mini batch generator
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # Iterate over batches
        for (
            obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            # hidden_states_batch,
            # masks_batch,
        ) in generator:

            original_batch_size = self.storage.num_envs * self.storage.num_transitions_per_env #obs_batch.batch_size[0]

            # Recompute actions log prob and entropy for current batch of transitions
            # Note: We need to do this because we updated the policy with the new parameters
            mu = self.actor(obs_batch)
            dist = Normal(mu, self.std.expand_as(mu))
            actions_log_prob_batch = (dist.log_prob(actions_batch) - torch.log(1 - torch.tanh(actions_batch).pow(2) + 1e-6)).sum(dim=-1)  # dist.log_prob(actions_batch).sum(dim=-1) 
            value_batch = self.critic(obs_batch)
            # Note: We only keep the entropy of the first augmentation (the original one)
            mu_batch = torch.tanh(dist.mean)[:original_batch_size]
            sigma_batch = dist.stddev[:original_batch_size]
            entropy_batch = dist.entropy().sum(dim=-1)[:original_batch_size]

            # Compute KL divergence and adapt the learning rate
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        dim=-1,
                    )
                    kl_mean = torch.mean(kl)

                    # Update the learning rate only on the main process
                    # TODO: Is this needed? If KL-divergence is the "same" across all GPUs,
                    #       then the learning rate should be the same across all GPUs.
                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    # Update the learning rate for all parameter groups
                    for param_group in self.optimizer_actor.param_groups:
                        param_group["lr"] = self.learning_rate
                    
                    # Update the learning rate for all parameter groups
                    for param_group in self.optimizer_critic.param_groups:
                        param_group["lr"] = self.learning_rate

            # Surrogate loss
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()

            # Compute the gradients for PPO
            self.optimizer_actor.zero_grad()
            self.optimizer_critic.zero_grad()
            loss.backward()
            # Apply the gradients for PPO
            if self.clip_grad_norm:
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer_actor.step()
            self.optimizer_critic.step()
            
            # Store the losses
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()
           

        # Divide the losses by the number of updates
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates

        # Clear the storage
        self.storage.clear()

        # Construct the loss dictionary
        loss_dict = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
        }
        
        self.loss_dict = loss_dict

    def get_policy(self):
        """Get the policy model."""
        return self.actor




# # Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# # All rights reserved.
# #
# # SPDX-License-Identifier: BSD-3-Clause

# #
# # This implementation borrows code from the implementation (https://github.com/leggedrobotics/rsl_rl/tree/main) 


# from __future__ import annotations

# import torch
# import torch.nn as nn
# import os
# from types import SimpleNamespace as SN
# from torch.distributions import Normal

# from RL.PPO.models import ActorNetwork, CriticNetwork
# from RL.PPO.rl_utils import RolloutStorage
# from lib.registry import AGENT_REGISTRY

# @AGENT_REGISTRY.register("PPO")
# class PPO:
#     """ Proximal Policy Optimization (PPO) algorithm implementation for continuous action spaces. (https://arxiv.org/abs/1707.06347)."""
#     "This implementation borrows code from the implementation (https://github.com/leggedrobotics/rsl_rl/tree/main)"

#     def __init__(self, params, logger, clock, mode='train', n_agents=1):

#         self.params = params
#         self.device = params.device

#         self.logger = logger
#         self.clock = clock

#         self.paths = SN()
#         self.paths.algorithm =  params.paths.rl_algorithm + "/" + params.rl_params.algorithm
#         os.makedirs(self.paths.algorithm , exist_ok=True)

#         self.paths.nets = self.paths.algorithm + "/nets"
#         os.makedirs(self.paths.nets, exist_ok=True)

#         self.paths.actor = self.paths.nets + "/actor_nets"
#         os.makedirs(self.paths.actor,  exist_ok=True)

#         self.paths.q = self.paths.nets+"/q_nets"
#         os.makedirs(self.paths.q,  exist_ok=True)

#         self.paths.optimizers = self.paths.nets+"/optimizers"
#         os.makedirs(self.paths.optimizers,  exist_ok=True)

#         # In training mode or eval mode
#         self.mode = mode
  
#         # PPO components
#         self.actor = ActorNetwork(params.rl_params.n_states, 
#                                   params.rl_params.n_actions,
#                                   params.rl_params.actor_hidden_layers,
#                                   self.device,
#                                   params.rl_params.is_discrete,
#                                   init_noise_std=params.rl_params.init_noise_std,
#                                   )
#         self.critic = CriticNetwork(params.rl_params.n_states, 
#                                     params.rl_params.n_actions,
#                                     params.rl_params.critic_hidden_layers,
#                                     self.device,
#                                     params.rl_params.is_discrete)
        
#         self.learning_rate          = float(self.params.rl_params.lr)

#         self.optimizer_actor = torch.optim.Adam(self.actor.parameters(), self.learning_rate)
#         self.optimizer_critic = torch.optim.Adam(self.critic.parameters(), self.learning_rate)
        
#         # Add storage
#         self.storage = RolloutStorage(params.rl_params.n_env*n_agents,
#                                       params.rl_params.num_steps_per_rollout,
#                                       params.rl_params.n_states,
#                                       params.rl_params.n_actions,
#                                       self.device)
#         self.transition = RolloutStorage.Transition()


#         # PPO parameters
#         self.clip_param             = self.params.rl_params.clip_param
#         self.num_learning_epochs    = self.params.rl_params.num_learning_epochs
#         self.num_mini_batches       = self.params.rl_params.num_mini_batches
#         self.value_loss_coef        = self.params.rl_params.value_loss_coef
#         self.entropy_coef           = self.params.rl_params.entropy_coef
#         self.gamma                  = self.params.rl_params.gamma
#         self.lam                    = self.params.rl_params.lam
#         self.max_grad_norm          = self.params.rl_params.max_grad_norm
#         self.use_clipped_value_loss = self.params.rl_params.use_clipped_value_loss
#         self.desired_kl             = self.params.rl_params.desired_kl
#         self.schedule               = self.params.rl_params.schedule
        
#         self.clip_grad_norm = self.params.rl_params.clip_grad_norm

#         # NOTE: exploration std now lives on the actor (self.actor.log_std),
#         # so it is included in actor.parameters() (trained) and
#         # actor.state_dict() (saved/loaded). No std parameter here.

#         # Disable args validation for speedup
#         Normal.set_default_validate_args(False)
        
#         self.loss_dict = None

#         self._eval_or_continue_training()

#         self.save_model()

#     def _eval_or_continue_training(self):
#         if self.params.continue_training:
#             self.load(self.params.checkpoint)
        
#         if self.mode == 'eval':
#             self.eval_mode()
#             self.load(self.params.checkpoint)

#     def eval_mode(self):
#         self.actor.eval()
#         self.critic.eval()

#     def train_mode(self):
#         self.actor.train()
#         self.critic.train()

#     def get_nets(self):
#         nets_list = [self.critic,
#                      self.actor]
#         return nets_list

#     def save_model(self):
#         # Save model
#         if self.mode == 'train':
#             torch.save(self.critic, self.paths.q +'/q_value_model.pth')
#             torch.save(self.actor, self.paths.actor+'/actor_net_model.pth')
#             torch.save(self.optimizer_actor, self.paths.optimizers+'/actor_net_optimizer.pth')
#             torch.save(self.optimizer_critic, self.paths.optimizers+'/critic_net_optimizer.pth')

#     def save(self):
#         # Save weights
#         if self.mode == 'train':
#             torch.save(self.critic.state_dict(), self.paths.q+'/q_value_net_'+str(self.clock.get('frame'))+'.pth')
#             torch.save(self.actor.state_dict(), self.paths.actor+'/actor_net_'+str(self.clock.get('frame'))+'.pth')
#             torch.save(self.optimizer_actor.state_dict(), self.paths.optimizers+'/actor_net_optimizer_'+str(self.clock.get('frame'))+'.pth')
#             torch.save(self.optimizer_critic.state_dict(), self.paths.optimizers+'/critic_net_optimizer_'+str(self.clock.get('frame'))+'.pth')
    
#     def get_losses(self):
#         if self.loss_dict is not None:
#             return self.loss_dict
#         else:
#             return {}
    
#     def load(self, ckpt, load_optimizer=True, strict=True, reset_std=False):
#         """Load a checkpoint.

#         Args:
#             ckpt: checkpoint id (frame) to load.
#             load_optimizer: if False, keep freshly-initialised Adam state instead
#                 of restoring the saved moments. Use False at a phase transition
#                 (e.g. solo leader -> joint), where the pretraining Adam moments
#                 are miscalibrated for the new joint loss landscape.
#             strict: passed to actor/critic load_state_dict. Use False when loading
#                 a checkpoint saved before log_std existed on the actor (the actor
#                 state_dict will be missing the 'log_std' key).
#             reset_std: if True, re-initialise log_std to init_noise_std after
#                 loading, restoring exploration width at the phase transition.
#         """

#         # Load NN Model
#         q_file_model = self.paths.q + '/q_value_model.pth'
#         actor_file_model = self.paths.actor + '/actor_net_model.pth'
#         optimizer_actor_file_model = self.paths.optimizers + '/actor_net_optimizer.pth'
#         optimizer_critic_file_model = self.paths.optimizers + '/critic_net_optimizer.pth'

#         self.critic = torch.load(q_file_model, map_location=self.device, weights_only=False)
#         self.actor = torch.load(actor_file_model, map_location=self.device, weights_only=False)
#         if load_optimizer:
#             self.optimizer_actor = torch.load(optimizer_actor_file_model, map_location=self.device, weights_only=False)
#             self.optimizer_critic = torch.load(optimizer_critic_file_model, map_location=self.device, weights_only=False)

#         # Load NN weights
#         q_file = self.paths.q+'/q_value_net_'+str(ckpt)+'.pth'
#         actor_file = self.paths.actor+'/actor_net_'+str(ckpt)+'.pth'
#         optimizer_actor_file = self.paths.optimizers+'/actor_net_optimizer_'+str(ckpt)+'.pth'
#         optimizer_critic_file = self.paths.optimizers+'/critic_net_optimizer_'+str(ckpt)+'.pth'

#         self.actor.load_state_dict(torch.load(actor_file, map_location=self.device, weights_only=True), strict=strict)
#         self.critic.load_state_dict(torch.load(q_file, map_location=self.device, weights_only=True), strict=strict)

#         # Re-initialise exploration std at a phase transition, if requested.
#         if reset_std and not self.actor.is_discrete:
#             with torch.no_grad():
#                 init_std = float(self.params.rl_params.init_noise_std)
#                 self.actor.log_std.copy_(
#                     torch.log(init_std * torch.ones_like(self.actor.log_std))
#                 )

#         # Rebuild the actor optimizer AFTER any std reset so log_std (and its
#         # possibly-reset value) is a fresh parameter group with zeroed moments.
#         if load_optimizer:
#             self.optimizer_actor.load_state_dict(torch.load(optimizer_actor_file, map_location=self.device, weights_only=True))
#             self.optimizer_critic.load_state_dict(torch.load(optimizer_critic_file, map_location=self.device, weights_only=True))
#             self._optimizer_to_device(self.optimizer_actor, self.device)
#             self._optimizer_to_device(self.optimizer_critic, self.device)
#         else:
#             # Fresh Adam state for the new phase.
#             self.optimizer_actor = torch.optim.Adam(self.actor.parameters(), self.learning_rate)
#             self.optimizer_critic = torch.optim.Adam(self.critic.parameters(), self.learning_rate)

#         self.logger.info(
#             f"Loaded PPO agent from checkpoint {ckpt} "
#             f"(load_optimizer={load_optimizer}, strict={strict}, reset_std={reset_std})"
#         )

#         self._nets_to_device()

    
#     def _nets_to_device(self):
#         self.actor.model.to(self.device)
#         if self.actor.is_discrete:
#             self.actor.logits.to(self.device)
#         else:
#             self.actor.mu.to(self.device)
#         self.critic.q_net.to(self.device)

#     def _optimizer_to_device(self, optimizer, device):
#         for state in optimizer.state.values():
#             for k, v in state.items():
#                 if torch.is_tensor(v):
#                     state[k] = v.to(device)


#     def act(self, obs: TensorDict, training=True) -> torch.Tensor:

#         # Compute the actions and values
#         mu = self.actor(obs).detach()
#         dist = Normal(mu, self.actor.std.expand_as(mu))
#         self.transition.actions = dist.sample().detach() #type: ignore
#         self.transition.values = self.critic(obs).detach()
#         self.transition.actions_log_prob = (dist.log_prob(self.transition.actions) - torch.log(1 - torch.tanh(self.transition.actions).pow(2) + 1e-6)).sum(dim=-1) #dist.log_prob(self.transition.actions).sum(dim=-1).detach()
#         # Store the PRE-tanh mean and std so the adaptive-KL schedule compares
#         # two Gaussians in the same (pre-squash) space, where sigma is defined.
#         # (Squashing only the mean while leaving sigma pre-tanh made the KL a
#         #  mixed-space quantity.)
#         self.transition.action_mean = dist.mean.detach()
#         self.transition.action_sigma = dist.stddev.detach()
#         # Record observations before env.step()
#         self.transition.observations = obs

#         if not training:
#             return  torch.tanh(dist.mean)  # type: ignore
#         else:
#             return torch.tanh(self.transition.actions)  # type: ignore     


#     def process_env_step(self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: SN)-> None:
#         # Record the rewards and dones
#         # Note: We clone here because later on we bootstrap the rewards based on timeouts
#         self.transition.rewards = rewards.clone()
#         self.transition.dones = dones

#         # Bootstrapping on time outs
#         if hasattr(extras, 'times_out') : 
#             self.transition.rewards += self.gamma * torch.squeeze(
#                 self.transition.values * extras.times_out.unsqueeze(1).to(self.device),  # type: ignore
#                 1,
#             )

#         # Record the transition
#         self.storage.add_transitions(self.transition)
#         self.transition.clear()

#     def compute_returns(self, obs: TensorDict) -> None:
#         st = self.storage
#         # Compute value for the last step
#         last_values = self.critic(obs).detach()
#         # Compute returns and advantages
#         advantage = 0
#         for step in reversed(range(st.num_transitions_per_env)):
#             # If we are at the last step, bootstrap the return value
#             next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
#             # 1 if we are not in a terminal state, 0 otherwise
#             next_is_not_terminal = 1.0 - st.dones[step].float()
#             # TD error: r_t + gamma * V(s_{t+1}) - V(s_t)
#             delta = st.rewards[step] + next_is_not_terminal * self.gamma * next_values - st.values[step]
#             # Advantage: A(s_t, a_t) = delta_t + gamma * lambda * A(s_{t+1}, a_{t+1})
#             advantage = delta + next_is_not_terminal * self.gamma * self.lam * advantage
#             # Return: R_t = A(s_t, a_t) + V(s_t)
#             st.returns[step] = advantage + st.values[step]
#         # Compute the advantages
#         st.advantages = st.returns - st.values
#         # Normalize the advantages
#         st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-8)

#     def update(self) -> dict[str, float]:
#         mean_value_loss = 0
#         mean_surrogate_loss = 0
#         mean_entropy = 0

#         # Get mini batch generator
#         generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

#         # Iterate over batches
#         for (
#             obs_batch,
#             actions_batch,
#             target_values_batch,
#             advantages_batch,
#             returns_batch,
#             old_actions_log_prob_batch,
#             old_mu_batch,
#             old_sigma_batch,
#             # hidden_states_batch,
#             # masks_batch,
#         ) in generator:

#             original_batch_size = self.storage.num_envs * self.storage.num_transitions_per_env #obs_batch.batch_size[0]

#             # Recompute actions log prob and entropy for current batch of transitions
#             # Note: We need to do this because we updated the policy with the new parameters
#             mu = self.actor(obs_batch)
#             dist = Normal(mu, self.actor.std.expand_as(mu))
#             # Log-Jacobian of the tanh squash, reused for both log_prob and the
#             # squashed-Gaussian entropy correction.
#             log_det_jacobian = torch.log(1 - torch.tanh(actions_batch).pow(2) + 1e-6).sum(dim=-1)
#             actions_log_prob_batch = dist.log_prob(actions_batch).sum(dim=-1) - log_det_jacobian
#             value_batch = self.critic(obs_batch)
#             # KL is computed in PRE-tanh space (where sigma is defined), so use
#             # the raw Gaussian mean on both sides — old_mu_batch is now stored
#             # pre-tanh in act() to match.
#             mu_batch = dist.mean[:original_batch_size]
#             sigma_batch = dist.stddev[:original_batch_size]
#             # Squashed-Gaussian entropy via change of variables:
#             #   H(a) = H(u) + E_u[ log(1 - tanh(u)^2) ]
#             # The second term (Monte-Carlo, one sample per transition) has no
#             # closed form; estimate it on the sampled actions.
#             entropy_batch = (dist.entropy().sum(dim=-1) + log_det_jacobian)[:original_batch_size]

#             # Compute KL divergence and adapt the learning rate
#             if self.desired_kl is not None and self.schedule == "adaptive":
#                 with torch.inference_mode():
#                     kl = torch.sum(
#                         torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
#                         + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
#                         / (2.0 * torch.square(sigma_batch))
#                         - 0.5,
#                         dim=-1,
#                     )
#                     kl_mean = torch.mean(kl)

#                     # Update the learning rate only on the main process
#                     # TODO: Is this needed? If KL-divergence is the "same" across all GPUs,
#                     #       then the learning rate should be the same across all GPUs.
#                     if kl_mean > self.desired_kl * 2.0:
#                         self.learning_rate = max(1e-5, self.learning_rate / 1.5)
#                     elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
#                         self.learning_rate = min(1e-2, self.learning_rate * 1.5)

#                     # Update the learning rate for all parameter groups
#                     for param_group in self.optimizer_actor.param_groups:
#                         param_group["lr"] = self.learning_rate
                    
#                     # Update the learning rate for all parameter groups
#                     for param_group in self.optimizer_critic.param_groups:
#                         param_group["lr"] = self.learning_rate

#             # Surrogate loss
#             ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
#             surrogate = -torch.squeeze(advantages_batch) * ratio
#             surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
#                 ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
#             )
#             surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

#             # Value function loss
#             if self.use_clipped_value_loss:
#                 value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
#                     -self.clip_param, self.clip_param
#                 )
#                 value_losses = (value_batch - returns_batch).pow(2)
#                 value_losses_clipped = (value_clipped - returns_batch).pow(2)
#                 value_loss = torch.max(value_losses, value_losses_clipped).mean()
#             else:
#                 value_loss = (returns_batch - value_batch).pow(2).mean()

#             loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()

#             # Compute the gradients for PPO
#             self.optimizer_actor.zero_grad()
#             self.optimizer_critic.zero_grad()
#             loss.backward()
#             # Apply the gradients for PPO
#             if self.clip_grad_norm:
#                 nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
#                 nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
#             self.optimizer_actor.step()
#             self.optimizer_critic.step()
            
#             # Store the losses
#             mean_value_loss += value_loss.item()
#             mean_surrogate_loss += surrogate_loss.item()
#             mean_entropy += entropy_batch.mean().item()
           

#         # Divide the losses by the number of updates
#         num_updates = self.num_learning_epochs * self.num_mini_batches
#         mean_value_loss /= num_updates
#         mean_surrogate_loss /= num_updates
#         mean_entropy /= num_updates

#         # Clear the storage
#         self.storage.clear()

#         # Construct the loss dictionary
#         loss_dict = {
#             "value": mean_value_loss,
#             "surrogate": mean_surrogate_loss,
#             "entropy": mean_entropy,
#         }
        
#         self.loss_dict = loss_dict

#     def get_policy(self):
#         """Get the policy model."""
#         return self.actor
    
#     def get_std(self):
#         """Get the policy model."""
#         return self.actor.std.detach()































  


    
    
  
