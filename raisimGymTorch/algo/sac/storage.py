import torch
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
import numpy as np


class RolloutStorage:
    def __init__(self, num_envs, num_transitions_per_env, buffer_size,
                 observation_shape, actions_shape, device):

        self.buffer_size = max(buffer_size // num_envs, 1)
        self.num_transitions_per_env = num_transitions_per_env
        self.num_envs = num_envs
        self.device = device

        self.observation = np.zeros([self.buffer_size, num_envs, *observation_shape], dtype=np.float32)
        self.next_observation = np.zeros([self.buffer_size, num_envs, *observation_shape], dtype=np.float32)
        self.rewards = np.zeros([self.buffer_size, num_envs, 1], dtype=np.float32)
        self.actions = np.zeros([self.buffer_size, num_envs, *actions_shape], dtype=np.float32)
        self.dones = np.zeros([self.buffer_size, num_envs, 1], dtype=bool)
        self.target_q_values = np.zeros([self.buffer_size, num_envs, 1], dtype=np.float32)

        self.pos = 0
        self.full = False

    def add_transitions(self, obs, actions, rewards, dones):
        if self.pos >= self.buffer_size:
            raise AssertionError("Rollout buffer overflow")
        self.observation[self.pos] = obs
        self.actions[self.pos] = actions
        self.rewards[self.pos] = rewards.reshape(-1, 1)
        self.dones[self.pos] = dones.reshape(-1, 1)
        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True
            self.pos = 0
            
    def add_last_transition(self, last_obs):
        self.next_observation[self.pos] = last_obs
        self.next_observation[self.pos-self.num_transitions_per_env:self.pos] = \
            self.observation[self.pos-self.num_transitions_per_env+1:self.pos+1]
        
    def to_tensor(self, array: np.ndarray, copy: bool = True) -> torch.Tensor:
        if copy:
            return torch.tensor(array, device=self.device)
        return torch.as_tensor(array, device=self.device)

    def sample(self, batch_size):

        upper_bound = self.buffer_size if self.full else self.pos
        batch_id = np.random.randint(0, upper_bound, size=batch_size)
        env_id = np.random.randint(0, self.num_envs, size=batch_size)
        return tuple(map(self.to_tensor, (
            self.observation[batch_id, env_id, :],
            self.next_observation[batch_id, env_id, :],
            self.actions[batch_id, env_id, :],
            self.rewards[batch_id, env_id, :],
            self.dones[batch_id, env_id, :].astype(np.float32),)))
