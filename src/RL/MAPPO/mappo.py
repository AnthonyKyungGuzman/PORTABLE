# Multi-Agent PPO (MAPPO) -- https://arxiv.org/abs/2103.01955
#
# This implementation is a direct, minimal-diff adaptation of RL/PPO/ppo.py: the decentralized
# actor (one policy shared by every co-trained agent, seeing only its own local observation) is
# reused verbatim, and the only structural change is the critic. PPO's critic sees a single
# agent's local observation; MAPPO's critic is *centralized* -- during training it sees the
# concatenated joint observation of every co-trained agent in the same environment ("global
# state"), which is the CTDE (centralized-training, decentralized-execution) recipe the MAPPO
# paper describes. Execution (act()) is unaffected: only the actor is ever needed at rollout/
# deployment time, so this is a drop-in alternative to "PPO" in AGENT_REGISTRY -- same
# constructor signature, same act/process_env_step/compute_returns/update/save/load contract --
# and needs no changes to any experiment/train.py or experiment/eval.py loop.

from __future__ import annotations

import torch
import torch.nn as nn
import os
from types import SimpleNamespace as SN
from torch.distributions import Normal

from RL.MAPPO.models import ActorNetwork, CentralizedCriticNetwork
from RL.MAPPO.mappo_utils import RolloutStorage
from lib.registry import AGENT_REGISTRY


@AGENT_REGISTRY.register("MAPPO")
class MAPPO:
    """Multi-Agent Proximal Policy Optimization with a centralized critic (https://arxiv.org/abs/2103.01955)."""
    "Adapted from this project's own RL/PPO/ppo.py, itself borrowing from https://github.com/leggedrobotics/rsl_rl/tree/main"

    def __init__(self, params, logger, clock, mode='train', n_agents=1):

        self.params = params
        self.device = params.device

        self.logger = logger
        self.clock = clock

        # Number of co-trained agents whose local observations are concatenated into the
        # centralized critic's joint/global state. Read from rl_params.n_agents_group so this is
        # explicit in the YAML and independent of the `n_agents` constructor kwarg (which, exactly
        # as in PPO, only sizes the rollout storage and defaults to 1 for single-agent callers).
        # Falls back to the constructor kwarg when the config does not set it, so a config written
        # for PPO keeps working unchanged if simply switched to algorithm: "MAPPO".
        self.n_agents = getattr(params.rl_params, 'n_agents_group', n_agents)

        self.paths = SN()
        self.paths.algorithm = params.paths.rl_algorithm + "/" + params.rl_params.algorithm
        os.makedirs(self.paths.algorithm, exist_ok=True)

        self.paths.nets = self.paths.algorithm + "/nets"
        os.makedirs(self.paths.nets, exist_ok=True)

        self.paths.actor = self.paths.nets + "/actor_nets"
        os.makedirs(self.paths.actor, exist_ok=True)

        self.paths.q = self.paths.nets + "/q_nets"
        os.makedirs(self.paths.q, exist_ok=True)

        self.paths.optimizers = self.paths.nets + "/optimizers"
        os.makedirs(self.paths.optimizers, exist_ok=True)

        # In training mode or eval mode
        self.mode = mode

        self.n_states = params.rl_params.n_states
        self.global_state_dim = self.n_states * self.n_agents

        # Decentralized actor -- identical to PPO's, one local observation per agent.
        self.actor = ActorNetwork(params.rl_params.n_states,
                                   params.rl_params.n_actions,
                                   params.rl_params.actor_hidden_layers,
                                   self.device,
                                   params.rl_params.is_discrete,
                                   init_noise_std=params.rl_params.init_noise_std,
                                   )
        # Centralized critic -- sees the joint state of all self.n_agents co-trained agents.
        self.critic = CentralizedCriticNetwork(self.global_state_dim,
                                                params.rl_params.critic_hidden_layers,
                                                self.device)

        self.learning_rate = float(self.params.rl_params.lr)

        self.optimizer_actor = torch.optim.Adam(self.actor.parameters(), self.learning_rate)
        self.optimizer_critic = torch.optim.Adam(self.critic.parameters(), self.learning_rate)

        # Add storage
        self.storage = RolloutStorage(params.rl_params.n_env * n_agents,
                                       params.rl_params.num_steps_per_rollout,
                                       params.rl_params.n_states,
                                       self.global_state_dim,
                                       params.rl_params.n_actions,
                                       self.device)
        self.transition = RolloutStorage.Transition()

        # PPO/MAPPO parameters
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
            torch.save(self.critic, self.paths.q + '/q_value_model.pth')
            torch.save(self.actor, self.paths.actor + '/actor_net_model.pth')
            torch.save(self.optimizer_actor, self.paths.optimizers + '/actor_net_optimizer.pth')
            torch.save(self.optimizer_critic, self.paths.optimizers + '/critic_net_optimizer.pth')

    def save(self):
        # Save weights
        if self.mode == 'train':
            torch.save(self.critic.state_dict(), self.paths.q + '/q_value_net_' + str(self.clock.get('frame')) + '.pth')
            torch.save(self.actor.state_dict(), self.paths.actor + '/actor_net_' + str(self.clock.get('frame')) + '.pth')
            torch.save(self.optimizer_actor.state_dict(), self.paths.optimizers + '/actor_net_optimizer_' + str(self.clock.get('frame')) + '.pth')
            torch.save(self.optimizer_critic.state_dict(), self.paths.optimizers + '/critic_net_optimizer_' + str(self.clock.get('frame')) + '.pth')

    def get_losses(self):
        if self.loss_dict is not None:
            return self.loss_dict
        else:
            return {}

    def load(self, ckpt, load_optimizer=True, strict=True, reset_std=False):
        """Load a checkpoint. See RL/PPO/ppo.py:PPO.load for argument semantics -- identical here."""

        # Load NN Model
        q_file_model = self.paths.q + '/q_value_model.pth'
        actor_file_model = self.paths.actor + '/actor_net_model.pth'
        optimizer_actor_file_model = self.paths.optimizers + '/actor_net_optimizer.pth'
        optimizer_critic_file_model = self.paths.optimizers + '/critic_net_optimizer.pth'

        self.critic = torch.load(q_file_model, map_location=self.device, weights_only=False)
        self.actor = torch.load(actor_file_model, map_location=self.device, weights_only=False)
        if load_optimizer:
            self.optimizer_actor = torch.load(optimizer_actor_file_model, map_location=self.device, weights_only=False)
            self.optimizer_critic = torch.load(optimizer_critic_file_model, map_location=self.device, weights_only=False)

        # Load NN weights
        q_file = self.paths.q + '/q_value_net_' + str(ckpt) + '.pth'
        actor_file = self.paths.actor + '/actor_net_' + str(ckpt) + '.pth'
        optimizer_actor_file = self.paths.optimizers + '/actor_net_optimizer_' + str(ckpt) + '.pth'
        optimizer_critic_file = self.paths.optimizers + '/critic_net_optimizer_' + str(ckpt) + '.pth'

        self.actor.load_state_dict(torch.load(actor_file, map_location=self.device, weights_only=True), strict=strict)
        self.critic.load_state_dict(torch.load(q_file, map_location=self.device, weights_only=True), strict=strict)

        if reset_std and not self.actor.is_discrete:
            with torch.no_grad():
                init_std = float(self.params.rl_params.init_noise_std)
                self.actor.log_std.copy_(
                    torch.log(init_std * torch.ones_like(self.actor.log_std))
                )

        if load_optimizer:
            self.optimizer_actor.load_state_dict(torch.load(optimizer_actor_file, map_location=self.device, weights_only=True))
            self.optimizer_critic.load_state_dict(torch.load(optimizer_critic_file, map_location=self.device, weights_only=True))
            self._optimizer_to_device(self.optimizer_actor, self.device)
            self._optimizer_to_device(self.optimizer_critic, self.device)
        else:
            self.optimizer_actor = torch.optim.Adam(self.actor.parameters(), self.learning_rate)
            self.optimizer_critic = torch.optim.Adam(self.critic.parameters(), self.learning_rate)

        self.logger.info(
            f"Loaded MAPPO agent from checkpoint {ckpt} "
            f"(load_optimizer={load_optimizer}, strict={strict}, reset_std={reset_std})"
        )

        self._nets_to_device()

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

    def _build_global_state(self, obs: torch.Tensor) -> torch.Tensor:
        """(n_envs*n_agents, n_states) local obs -> (n_envs*n_agents, n_agents*n_states) joint state.

        Rows are assumed env-major (row = env_idx * n_agents + agent_idx), matching the
        convention already used across experiment/RL_leader_and_PPO (see e.g.
        `states.view(n_envs, n_agents, n_states)` in train_w_coord_layer.py). Every agent's row
        for a given env gets the *same* joint state -- the standard MAPPO "AS" (agent-specific
        state = concat of all local obs) centralized critic input.
        """
        n_envs = obs.shape[0] // self.n_agents
        states_3d = obs.view(n_envs, self.n_agents, self.n_states)
        joint_state = states_3d.reshape(n_envs, self.global_state_dim)
        return joint_state.repeat_interleave(self.n_agents, dim=0)

    def act(self, obs: torch.Tensor, training=True) -> torch.Tensor:

        # Pure inference (deployment/eval): only the decentralized actor is needed -- see the
        # module docstring. Skipping the centralized critic here also means act() no longer
        # requires `obs` to carry exactly the training-time `n_agents_group` agents per env (the
        # critic's global state is built from self.n_agents, fixed at construction time from
        # training); inference can be run with any number of agents, e.g. a follower policy
        # queried on a leader/follower split, or a formation with a different agent count than
        # it was trained with.
        if not training:
            with torch.no_grad():
                mu = self.actor(obs)
            return torch.tanh(mu)  # type: ignore

        # Training rollout: also compute the centralized critic's value estimate and stash
        # everything process_env_step()/compute_returns() need for this transition.
        mu = self.actor(obs).detach()
        dist = Normal(mu, self.actor.std.expand_as(mu))
        self.transition.actions = dist.sample().detach()  # type: ignore
        global_state = self._build_global_state(obs)
        self.transition.values = self.critic(global_state).detach()
        self.transition.actions_log_prob = (dist.log_prob(self.transition.actions) - torch.log(1 - torch.tanh(self.transition.actions).pow(2) + 1e-6)).sum(dim=-1)
        self.transition.action_mean = dist.mean.detach()
        self.transition.action_sigma = dist.stddev.detach()
        # Record observations before env.step()
        self.transition.observations = obs
        self.transition.global_states = global_state

        return torch.tanh(self.transition.actions)  # type: ignore

    def process_env_step(self, obs: torch.Tensor, rewards: torch.Tensor, dones: torch.Tensor, extras: SN) -> None:
        # Record the rewards and dones
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones

        # Bootstrapping on time outs
        if hasattr(extras, 'times_out'):
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * extras.times_out.unsqueeze(1).to(self.device),  # type: ignore
                1,
            )

        # Record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()

    def compute_returns(self, obs: torch.Tensor) -> None:
        st = self.storage
        # Compute value for the last step using the centralized critic
        last_values = self.critic(self._build_global_state(obs)).detach()
        # Compute returns and advantages (identical GAE-lambda recursion to PPO)
        advantage = 0
        for step in reversed(range(st.num_transitions_per_env)):
            next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
            next_is_not_terminal = 1.0 - st.dones[step].float()
            delta = st.rewards[step] + next_is_not_terminal * self.gamma * next_values - st.values[step]
            advantage = delta + next_is_not_terminal * self.gamma * self.lam * advantage
            st.returns[step] = advantage + st.values[step]
        st.advantages = st.returns - st.values
        st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-8)

    def update(self) -> dict[str, float]:
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for (
            obs_batch,
            global_states_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
        ) in generator:

            original_batch_size = self.storage.num_envs * self.storage.num_transitions_per_env

            # Decentralized actor forward pass (local obs only)
            mu = self.actor(obs_batch)
            dist = Normal(mu, self.actor.std.expand_as(mu))
            log_det_jacobian = torch.log(1 - torch.tanh(actions_batch).pow(2) + 1e-6).sum(dim=-1)
            actions_log_prob_batch = dist.log_prob(actions_batch).sum(dim=-1) - log_det_jacobian
            # Centralized critic forward pass (joint/global state)
            value_batch = self.critic(global_states_batch)

            mu_batch = dist.mean[:original_batch_size]
            sigma_batch = dist.stddev[:original_batch_size]
            entropy_batch = (dist.entropy().sum(dim=-1) + log_det_jacobian)[:original_batch_size]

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

                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    for param_group in self.optimizer_actor.param_groups:
                        param_group["lr"] = self.learning_rate

                    for param_group in self.optimizer_critic.param_groups:
                        param_group["lr"] = self.learning_rate

            # Surrogate loss
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss (centralized critic)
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

            self.optimizer_actor.zero_grad()
            self.optimizer_critic.zero_grad()
            loss.backward()
            if self.clip_grad_norm:
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer_actor.step()
            self.optimizer_critic.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates

        self.storage.clear()

        loss_dict = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
        }

        self.loss_dict = loss_dict

    def get_policy(self):
        """Get the (decentralized) policy model."""
        return self.actor

    def get_std(self):
        return self.actor.std.detach()
