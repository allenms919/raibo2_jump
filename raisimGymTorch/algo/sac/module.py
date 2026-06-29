import torch.nn as nn
import numpy as np
import torch
from torch.distributions import Normal


class Actor:
    def __init__(self, architecture, distribution, device='cpu'):
        super(Actor, self).__init__()

        self.architecture = architecture
        self.distribution = distribution
        self.architecture.to(device)
        self.device = device
        self.networks = {'actor_architecture': self.architecture}

    def sample(self, obs):
        action_mean, action_log_std = self.architecture(obs.detach())
        return self.distribution.sample(action_mean, action_log_std).cpu().numpy()

    def evaluate(self, obs):
        action_mean, action_log_std = self.architecture(obs)
        return self.distribution.evaluate(action_mean, action_log_std)

    def parameters(self):
        return [*self.architecture.parameters()]

    def state_dict(self):
        return {'{}_state_dict'.format(key): arch.state_dict() for key, arch in self.networks.items()}

    def noiseless_action(self, obs):
        sample, log_std = self.architecture(torch.from_numpy(obs).to(self.device))
        return self.distribution(sample, log_std, deterministic=True)

    @property
    def obs_shape(self):
        return self.architecture.input_shape

    @property
    def action_shape(self):
        return self.architecture.output_shape

    def compile(self, mode):
        self.architecture = torch.compile(self.architecture, mode=mode)


class Critic:
    def __init__(self, architectures, obs_dim, act_dim, device='cpu'):
        super(Critic, self).__init__()
        self.architectures = architectures
        self.n_critics = len(architectures)
        for arch in architectures:
            arch.to(device)
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.networks = {'critic_{}_architecture'.format(i): arch
                         for i, arch in enumerate(self.architectures)}

    def evaluate(self, obs, action):
        critic_input = torch.cat([obs, action], dim=-1)
        return tuple(arch.architecture(critic_input) for arch in self.architectures)

    def parameters(self):
        params = []
        for arch in self.architectures:
            params += [*arch.parameters()]
        return params

    def state_dict(self):
        return {'{}_state_dict'.format(key): arch.state_dict() for key, arch in self.networks.items()}

    @property
    def obs_shape(self):
        return [self.obs_dim]

    def compile(self, mode):
        for i in range(self.n_critics):
            self.architectures[i] = torch.compile(self.architectures[i], mode=mode)


class MLP(nn.Module):
    def __init__(self, shape, actionvation_fn, input_size, output_size):
        super(MLP, self).__init__()
        self.activation_fn = actionvation_fn

        modules = [nn.Linear(input_size, shape[0]), self.activation_fn()]
        scale = [np.sqrt(2)]

        for idx in range(len(shape)-1):
            modules.append(nn.Linear(shape[idx], shape[idx+1]))
            modules.append(self.activation_fn())
            scale.append(np.sqrt(2))

        modules.append(nn.Linear(shape[-1], output_size))
        self.architecture = nn.Sequential(*modules)
        scale.append(np.sqrt(2))

        self.init_weights(self.architecture, scale)
        self.input_shape = [input_size]
        self.output_shape = [output_size]

    @staticmethod
    def init_weights(sequential, scales):
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]

    def forward(self, x):
        return self.architecture(x)


class StochasticMLP(nn.Module):
    def __init__(self, shape, actionvation_fn, input_size, output_size):
        super(StochasticMLP, self).__init__()
        self.activation_fn = actionvation_fn

        modules = [nn.Linear(input_size, shape[0]), self.activation_fn()]
        scale = [np.sqrt(2)]

        for idx in range(len(shape)-1):
            modules.append(nn.Linear(shape[idx], shape[idx+1]))
            modules.append(self.activation_fn())
            scale.append(np.sqrt(2))

        self.architecture = nn.Sequential(*modules)
        self.mu = nn.Linear(shape[-1], output_size)
        self.log_std = nn.Linear(shape[-1], output_size)

        # initialize weights
        for idx, module in enumerate(mod for mod in self.architecture if isinstance(mod, nn.Linear)):
            torch.nn.init.orthogonal_(module.weight, gain=scale[idx])
        torch.nn.init.orthogonal_(self.mu.weight, gain=np.sqrt(2))
        torch.nn.init.orthogonal_(self.log_std.weight, gain=np.sqrt(2))

        self.input_shape = [input_size]
        self.output_shape = [output_size]

    def forward(self, x):
        return self.mu(self.architecture(x)), self.log_std(self.architecture(x))


class SquashedDiagGaussianDistribution:
    def __init__(self, dim, epsilon=1e-6, log_std_clip=(-20, 2)):
        self.dim = dim
        self.std = None
        self.distribution = None
        self.gaussian_samples = None
        self.epsilon = epsilon
        self.log_std_min = log_std_clip[0]
        self.log_std_max = log_std_clip[1]

    def sample(self, mean, log_std, deterministic=False):
        if deterministic:
            return torch.tanh(mean)

        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        self.std = log_std.exp()
        self.distribution = Normal(mean, torch.ones_like(mean) * self.std)
        self.gaussian_samples = self.distribution.rsample()
        return torch.tanh(self.gaussian_samples)

    def evaluate(self, mean, log_std):
        samples = self.sample(mean, log_std)
        log_prob = self.distribution.log_prob(self.gaussian_samples).sum(dim=-1)
        log_prob -= torch.sum(torch.log(1 - samples**2 + self.epsilon), dim=-1)
        return samples, log_prob
