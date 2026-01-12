import numpy as np
import torch

from torch import distributions
import torch.nn.functional as F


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
        # TODO: Fix this for n agents
        idxs = np.random.randint(0,
                                 self.capacity if self.full else self.idx,
                                 size=batch_size)

        # obses = torch.as_tensor(self.obses[idxs], device=self.device).float().reshape(batch_size, self.num_agents, -1)
        # actions = torch.as_tensor(self.actions[idxs], device=self.device).reshape(batch_size, self.num_agents, -1)
        # rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        # next_obses = torch.as_tensor(self.next_obses[idxs], device=self.device).float().reshape(batch_size, self.num_agents, -1)
        obses = torch.as_tensor(self.obses[idxs], device=self.device).float().reshape(batch_size,  -1)
        actions = torch.as_tensor(self.actions[idxs], device=self.device).reshape(batch_size, -1)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        next_obses = torch.as_tensor(self.next_obses[idxs], device=self.device).float().reshape(batch_size, -1)
        dones = torch.as_tensor(self.dones[idxs], device=self.device)

        return obses, actions, rewards, next_obses, dones



class GumbelSoftmax(distributions.RelaxedOneHotCategorical):

    '''
    This implementation borrows code from the implementation (https://github.com/kengz/SLM-Lab/blob/master/slm_lab/agent/algorithm/sac.py)

    A differentiable Categorical distribution using reparametrization trick with Gumbel-Softmax
    Explanation http://amid.fish/assets/gumbel.html
    NOTE: use this in place PyTorch's RelaxedOneHotCategorical distribution since its log_prob is not working right (returns positive values)
    Papers:
    [1] The Concrete Distribution: A Continuous Relaxation of Discrete Random Variables (Maddison et al, 2017)
    [2] Categorical Reparametrization with Gumbel-Softmax (Jang et al, 2017)
    '''

    def sample(self, sample_shape=torch.Size()):
        '''Gumbel-softmax sampling. Note rsample is inherited from RelaxedOneHotCategorical'''
        u = torch.empty(self.logits.size(), device=self.logits.device, dtype=self.logits.dtype).uniform_(0, 1)
        noisy_logits = self.logits - torch.log(-torch.log(u))
        return torch.argmax(noisy_logits, dim=-1)

    def rsample(self, sample_shape=torch.Size()):
        '''
        Gumbel-softmax resampling using the Straight-Through trick.
        Credit to Ian Temple for bringing this to our attention. To see standalone code of how this works, refer to https://gist.github.com/yzh119/fd2146d2aeb329d067568a493b20172f
        '''
        rout = super().rsample(sample_shape)  # differentiable
        out = F.one_hot(torch.argmax(rout, dim=-1), self.logits.shape[-1]).float()
        return (out - rout).detach() + rout

    def log_prob(self, value):
        '''value is one-hot or relaxed'''
        if value.shape != self.logits.shape:
            value = F.one_hot(value.long(), self.logits.shape[-1]).float()
            assert value.shape == self.logits.shape
        return - torch.sum(- value * F.log_softmax(self.logits, -1), -1)