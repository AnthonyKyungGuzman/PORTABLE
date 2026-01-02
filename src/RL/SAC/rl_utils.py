import numpy as np
import torch


class ReplayBuffer(object):
    """Buffer to store environment transitions."""
    def __init__(self, obs_shape, action_shape, num_envs, num_agents, capacity, device):
        self.capacity = capacity
        self.device = device
        self.num_envs = num_envs
        self.num_agents = num_agents

        self.obses = np.empty((capacity, obs_shape), dtype=np.float32)
        self.next_obses = np.empty((capacity, obs_shape), dtype=np.float32)
        self.actions = np.empty((capacity, action_shape), dtype=np.float32)
        self.rewards = np.empty((capacity, num_agents), dtype=np.float32)
        self.dones = np.empty((capacity, 1), dtype=np.float32)

        self.idx = 0
        self.last_save = 0
        self.full = False

    def __len__(self):
        return self.capacity if self.full else self.idx

    def add(self, obs, action, reward, next_obs, done):
        for _ in range(self.num_envs):
            np.copyto(self.obses[self.idx], obs[_].flatten())
            np.copyto(self.actions[self.idx], action[_].flatten())
            np.copyto(self.rewards[self.idx], reward[_].flatten())
            np.copyto(self.next_obses[self.idx], next_obs[_].flatten())
            np.copyto(self.dones[self.idx], done[_])

            self.idx = (self.idx + 1) % self.capacity
            self.full = self.full or self.idx == 0

    def sample(self, batch_size):
        idxs = np.random.randint(0,
                                 self.capacity if self.full else self.idx,
                                 size=batch_size)

        obses = torch.as_tensor(self.obses[idxs], device=self.device).float().reshape(batch_size, self.num_agents, -1)
        actions = torch.as_tensor(self.actions[idxs], device=self.device).reshape(batch_size, self.num_agents, -1)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        next_obses = torch.as_tensor(self.next_obses[idxs], device=self.device).float().reshape(batch_size, self.num_agents, -1)
        dones = torch.as_tensor(self.dones[idxs], device=self.device)

        return obses, actions, rewards, next_obses, dones
