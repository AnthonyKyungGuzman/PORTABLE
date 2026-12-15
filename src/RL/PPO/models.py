# import torch
# import torch.nn as nn

# class MLP(nn.Module):
#     def __init__(self, dimensions, activation=nn.ReLU):
#         super(MLP, self).__init__()
        
#         layers = []
#         for i in range(len(dimensions) - 1):
#             in_dim = dimensions[i]
#             out_dim = dimensions[i + 1]
            
#             layers.append(nn.Linear(in_dim, out_dim))
            
#             if i < len(dimensions) - 2:
#                 layers.append(activation())
        
#         self.model = nn.Sequential(*layers)

#     def forward(self, x):
#         return self.model(x)
    
# class CriticNetwork(nn.Module):
#     def __init__(self, state_dim, action_dim, hidden_dims, device='cpu', is_discrete=False):
#         super(CriticNetwork, self).__init__()

#         self.state_dim = state_dim
#         self.action_dim = action_dim
#         self.is_discrete = is_discrete
#         self.q_net = MLP([self.state_dim] + hidden_dims + [1]).to(device)
#         self.device = device

#     def forward(self, state):
#         return self.q_net(state)


# class ActorNetwork(nn.Module):
#     def __init__(self, state_dim, action_dim, hidden_dims, device='cpu', is_discrete=False):
#         super(ActorNetwork, self).__init__()

#         self.state_dim = state_dim
#         self.action_dim = action_dim
#         self.device = device
#         self.is_discrete = is_discrete

#         self.model = MLP([self.state_dim] + hidden_dims).to(device)
        
#         if self.is_discrete:
#             self.logits = nn.Linear(hidden_dims[-1], self.action_dim).to(device)
#         else:
#             self.mu = nn.Linear(hidden_dims[-1], self.action_dim).to(device)        

#     def forward(self, state):

#         features = self.model(state)
        
#         if self.is_discrete:
#             return self.logits(features)
#         else:
#             return self.mu(features)  
           
        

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
    def __init__(self, state_dim, action_dim, hidden_dims, device='cpu', is_discrete=False):
        super(CriticNetwork, self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.is_discrete = is_discrete
        self.q_net = MLP([self.state_dim] + hidden_dims + [1]).to(device)
        self.device = device

    def forward(self, state):
        return self.q_net(state)


class ActorNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dims, device='cpu', is_discrete=False, init_noise_std=1.0):
        super(ActorNetwork, self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        self.is_discrete = is_discrete

        self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(self.action_dim, device=device)))

        self.model = MLP([self.state_dim] + hidden_dims).to(device)
        
        if self.is_discrete:
            self.logits = nn.Linear(hidden_dims[-1], self.action_dim).to(device)
        else:
            self.mu = nn.Linear(hidden_dims[-1], self.action_dim).to(device) 

    @property
    def std(self):
        """Standard deviation of the action distribution. exp() keeps it positive."""
        return self.log_std.exp()       

    def forward(self, state):

        features = self.model(state)
        
        if self.is_discrete:
            return self.logits(features)
        else:
            return self.mu(features)  
           
        

