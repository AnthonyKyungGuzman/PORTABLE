import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, dimensions, activation=nn.ReLU):
        super(MLP, self).__init__()
        
        layers = []
        for i in range(len(dimensions) - 1):
            in_dim = dimensions[i]
            out_dim = dimensions[i + 1]
            
            layers.append(nn.Linear(in_dim, out_dim))
            
            if i < len(dimensions) - 2:
                layers.append(activation())
        
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)
    
class CriticNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dims, device='cpu', is_discrete=False, n_actions_discrete=None):
        super(CriticNetwork, self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.is_discrete = is_discrete
        if is_discrete:
            self.action_dim = sum(n_actions_discrete)
        self.q_net = MLP([self.state_dim + self.action_dim] + hidden_dims + [1]).to(device)
        self.device = device

    def forward(self, state, action):
        xu = torch.cat([state, action], dim=-1)

        q_value = self.q_net(xu)

        return q_value

class ActorNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dims, device='cpu', is_discrete=False, n_actions_discrete=None):
        super(ActorNetwork, self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        self.is_discrete = is_discrete
        if is_discrete:
            self.model = MLP([self.state_dim] + hidden_dims).to(device)
            if len(hidden_dims) > 0:
                for output in range(self.action_dim):
                    if output == 0:
                        self.model_out = MLP([hidden_dims[-1]] + [n_actions_discrete[output]]).to(device)
                    else:
                        self.model_out = nn.ModuleList(
                            [*self.model_out,
                             MLP([hidden_dims[-1]] + [n_actions_discrete[output]]).to(device)]
                        )
        else:
            self.model = MLP([self.state_dim] + hidden_dims + [self.action_dim]).to(device)
        
        


    def forward(self, state):
        
        if self.is_discrete:
            features = self.model(state)
            action_probs = []
            for output in range(self.action_dim):
                action_prob = torch.softmax(self.model_out[output](features), dim=-1)
                action_probs.append(action_prob)
            return torch.cat(action_probs, dim=-1)
        else:
            return self.model(state)

