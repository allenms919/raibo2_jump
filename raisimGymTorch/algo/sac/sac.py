from datetime import datetime
import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from .storage import RolloutStorage
from .util import zip_strict, polyak_update


class SAC:
    def __init__(self,
                 actor,
                 critic,
                 num_envs,
                 num_transitions_per_env,
                 num_learning_epochs,
                 buffer_size=1000000,
                 batch_size=256,
                 gamma=0.99,
                 tau=0.005,
                 initial_entropy_coef=1.0,
                 learning_rate=3e-4,
                 learning_rate_schedule='adaptive',
                 target_update_interval=1,
                 desired_kl=0.01,
                 log_dir='run',
                 device='cpu',
                 prioritized_replay=False
                 ):

        # SAC components
        self.actor = actor
        self.critic = critic
        self.critic_target = copy.deepcopy(critic)
        self.target_update_interval = target_update_interval
        self.storage = RolloutStorage(num_envs, num_transitions_per_env, buffer_size,
                                      actor.obs_shape, actor.action_shape, device)

        # TODO: implement prioritized replay
        self.prioritized_replay = prioritized_replay

        # automatic setting for target entropy
        self.target_entropy = float(-np.prod(actor.action_shape).astype(np.float32))

        # automatic learning for entropy coefficient
        self.log_entropy_coef = torch.log(torch.ones(1, device=device) * initial_entropy_coef).requires_grad_(True)
        
        # optimizer
        self.optimizer = {'actor': optim.Adam(self.actor.parameters(), lr=learning_rate),
                          'critic': optim.Adam(self.critic.parameters(), lr=learning_rate),
                          'entropy_coef': optim.Adam([self.log_entropy_coef], lr=learning_rate)}
        self.device = device

        # env parameters
        self.num_transitions_per_env = num_transitions_per_env
        self.num_envs = num_envs

        # SAC parameters
        self.num_learning_epochs = num_learning_epochs
        self.batch_size = batch_size
        self.gamma = gamma
        self.tau = tau

        # Log
        self.log_dir = os.path.join(log_dir, datetime.now().strftime('%b%d_%H-%M-%S'))
        self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        self.tot_timesteps = 0
        self.tot_time = 0

        # ADAM
        self.learning_rate = learning_rate
        self.desired_kl = desired_kl
        self.schedule = learning_rate_schedule

        # temps
        self.actions = None
        self.observation = None

    def act(self, observation):
        self.observation = observation
        with torch.no_grad():
            self.actions = self.actor.sample(torch.from_numpy(observation).to(self.device))
        return self.actions

    def step(self, action, rews, dones):
        self.storage.add_transitions(self.observation, action, rews, dones)

    def update(self, observation, log_this_iteration, update):
        self.storage.add_last_transition(observation)
        infos = self._train_step(log_this_iteration)
        if log_this_iteration:
            self.log({**locals(), **infos, 'it': update})

    def log(self, variables):
        self.tot_timesteps += self.num_transitions_per_env * self.num_envs
        mean_std = self.actor.distribution.std.mean()
        self.writer.add_scalar('SAC/entropy_coef', variables['mean_entropy_coef'], variables['it'])
        self.writer.add_scalar('SAC/entropy_coef_loss', variables['mean_entropy_coef_loss'], variables['it'])
        self.writer.add_scalar('SAC/critic_loss', variables['mean_critic_loss'], variables['it'])
        self.writer.add_scalar('SAC/actor_loss', variables['mean_actor_loss'], variables['it'])
        self.writer.add_scalar('SAC/mean_noise_std', mean_std.item(), variables['it'])
        self.writer.add_scalar('SAC/learning_rate', self.learning_rate, variables['it'])

    def _train_step(self, log_this_iteration):
        mean_entropy_coef_loss = 0
        mean_entropy_coef = 0
        mean_actor_loss = 0
        mean_critic_loss = 0

        for epoch in range(self.num_learning_epochs):

            # Sample
            observations, next_observations, actions, rewards, dones = self.storage.sample(self.batch_size)

            # Entropy coefficient loss
            new_actions, actions_log_prob = self.actor.evaluate(observations)
            entropy_coef = torch.exp(self.log_entropy_coef.detach())
            entropy_coef_loss = -(self.log_entropy_coef * (
                    actions_log_prob.detach() + self.target_entropy)).mean()

            # Entropy coefficient update
            self.optimizer["entropy_coef"].zero_grad()
            entropy_coef_loss.backward()
            self.optimizer["entropy_coef"].step()

            # Calculate target Q-values
            with torch.no_grad():
                new_next_actions, next_actions_log_prob = self.actor.evaluate(next_observations)
                next_q_values = torch.cat(self.critic_target.evaluate(next_observations, new_next_actions), dim=1)
                next_q_values, _ = torch.min(next_q_values, dim=1, keepdim=True)
                next_q_values = next_q_values - entropy_coef * next_actions_log_prob.reshape(-1, 1)
                target_q_values = rewards + (1 - dones) * self.gamma * next_q_values

            # Critic loss
            current_q_values = self.critic.evaluate(observations, actions)
            critic_loss = 0.5 * sum(nn.functional.mse_loss(current_q, target_q_values)
                                    for current_q in current_q_values)

            # Critic update
            self.optimizer["critic"].zero_grad()
            critic_loss.backward()
            self.optimizer["critic"].step()

            # Actor loss
            new_q_values = torch.cat(self.critic.evaluate(observations, new_actions), dim=-1)
            new_q_min, _ = torch.min(new_q_values, dim=1, keepdim=True)
            actor_loss = (entropy_coef * actions_log_prob - new_q_min).mean()

            # Actor update
            self.optimizer["actor"].zero_grad()
            actor_loss.backward()
            self.optimizer["actor"].step()

            # Update target networks
            if epoch % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)

            if log_this_iteration:
                mean_entropy_coef += entropy_coef
                mean_entropy_coef_loss += entropy_coef_loss.item()
                mean_critic_loss += critic_loss.item()
                mean_actor_loss += actor_loss.item()

        if log_this_iteration:
            num_updates = self.num_learning_epochs
            mean_entropy_coef /= num_updates
            mean_entropy_coef_loss /= num_updates
            mean_critic_loss /= num_updates
            mean_actor_loss /= num_updates

        return locals()
