import torch.nn as nn

# The decentralized actor is architecturally identical to PPO's -- each agent still only
# sees its own local observation at execution time (CTDE: centralized training,
# decentralized execution). Reused as-is instead of duplicated.
from RL.PPO.models import MLP, ActorNetwork  # noqa: F401


class CentralizedCriticNetwork(nn.Module):
    """Centralized state-value critic used only during training (MAPPO).

    Unlike PPO's CriticNetwork, which only sees a single agent's local observation,
    this critic sees the concatenation of every co-trained agent's local observation
    for a given environment (the "joint"/global state). This is the one structural
    difference between MAPPO and parameter-shared IPPO: the actor stays decentralized,
    the critic becomes centralized.
    """

    def __init__(self, global_state_dim, hidden_dims, device='cpu'):
        super(CentralizedCriticNetwork, self).__init__()

        self.global_state_dim = global_state_dim
        self.q_net = MLP([self.global_state_dim] + hidden_dims + [1]).to(device)
        self.device = device

    def forward(self, global_state):
        return self.q_net(global_state)
