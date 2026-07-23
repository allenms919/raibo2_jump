import time
import torch
import torch.nn as nn
import numpy as np
import raisimGymTorch.algo.ppo.module as ppo_module
import raisimGymTorch.algo.ppo.storage as ppo_storage
from typing import Tuple, Optional
Tensor = torch.Tensor


class RecurrentPatternNetwork(nn.Module):
    def __init__(self, obs_dim, act_dim, cfg):
        super(RecurrentPatternNetwork, self).__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim

        self.history_enc = nn.GRU(input_size=obs_dim,
                                  hidden_size=cfg["history_encoder"]["hidden_dim"],
                                  num_layers=cfg["history_encoder"]["num_layers"])
        self.mapper = ppo_module.MLP(shape=cfg['mapper']['architecture'],
                                     actionvation_fn=nn.LeakyReLU,
                                     input_size=cfg["history_encoder"]["hidden_dim"],
                                     output_size=cfg["mapper"]["output_dim"])
        self.pattern_gen = nn.GRU(input_size=cfg["mapper"]["output_dim"] // 4,
                                  hidden_size=cfg["pattern_encoder"]["hidden_dim"],
                                  num_layers=cfg["pattern_encoder"]["num_layers"])
        self.motor_net = ppo_module.MLP(shape=cfg['motor_net']['architecture'],
                                        actionvation_fn=nn.LeakyReLU,
                                        input_size=cfg["pattern_encoder"]["hidden_dim"],
                                        output_size=act_dim // 4)
        self.init_weights(self.modules)
        self.hidden_shape = (None, None)
        self.input_shape = [obs_dim]
        self.output_shape = [act_dim]

    @staticmethod
    def init_weights(modules):
        for m in modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('leaky_relu'))
            if isinstance(m, nn.GRU):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.orthogonal_(param.data, gain=nn.init.calculate_gain('sigmoid'))

    def forward(self, obs: torch.Tensor,
                hidden: Tuple[Optional[Tensor], Optional[Tensor]] = (None, None)) \
            -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        x = obs.unsqueeze(0) if obs.dim() == 2 else obs
        h_h, h_p = hidden

        x, h_h = self.history_enc(x, h_h)
        x = self.mapper(x)
        x = torch.cat(torch.chunk(x, 4, dim=-1), dim=1)
        x, h_p = self.pattern_gen(x, h_p)
        x = self.motor_net(x)
        x = torch.cat(torch.chunk(x, 4, dim=1), dim=-1)
        return x.squeeze() if obs.dim() == 2 else x, (h_h, h_p)


class RecurrentActorNetwork(nn.Module):
    # Observation layout (66-dim total):
    #   [0:4]   command (max_height, vx, vy, yaw)  — MLP only: goal signal
    #   [4:8]   jump phase one-hot (4)              — MLP only: conditioning signal
    #   [8:11]  base orientation (z-row)            — GRU: physical quantity
    #   [11:14] body angular velocity               — GRU: physical quantity
    #   [14:26] joint angles (12)                   — GRU: physical quantity
    #   [26:38] joint velocities (12)               — GRU: physical quantity
    #   [38:50] previous action (12)                — GRU: physical quantity
    #   [50:53] body linear velocity (body frame)   — GRU: physical quantity
    #   [53]    body height above ground             — GRU: physical quantity
    #   [54:66] foot GRF 3D×4 (body frame)          — GRU: physical quantity
    CMD_DIM   = 4   # obs[0:4]
    PHASE_DIM = 4   # obs[4:8]

    def __init__(self, obs_dim, act_dim, cfg):
        super(RecurrentActorNetwork, self).__init__()
        self.obs_dim  = obs_dim
        self.act_dim  = act_dim
        self.phys_dim = obs_dim - self.CMD_DIM - self.PHASE_DIM  # 58: obs[8:66]

        self.history_enc = nn.GRU(input_size=self.phys_dim,                          # 58
                                  hidden_size=cfg["recurrent_encoder"]["hidden_dim"],
                                  num_layers=cfg["recurrent_encoder"]["num_layers"])
        self.mapper = ppo_module.MLP(shape=cfg['mapper']['architecture'],
                                     actionvation_fn=nn.LeakyReLU,
                                     input_size=cfg["recurrent_encoder"]["hidden_dim"] + obs_dim,  # 128+66=194
                                     output_size=act_dim)
        self.init_weights(self.modules)
        self.hidden_shape = None
        self.input_shape = [obs_dim]
        self.output_shape = [act_dim]

    @staticmethod
    def init_weights(modules):
        for m in modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('leaky_relu'))
            if isinstance(m, nn.GRU):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.orthogonal_(param.data, gain=nn.init.calculate_gain('sigmoid'))

    def forward(self, obs: torch.Tensor,
                hidden: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        ob   = obs.unsqueeze(0) if obs.dim() == 2 else obs
        phys = ob[..., self.CMD_DIM + self.PHASE_DIM:]       # obs[8:66]: proprioception + GRF

        x, hidden = self.history_enc(phys, hidden)          # GRU sees physical quantities + GRF
        x = self.mapper(torch.cat((x, ob), dim=-1))         # MLP sees GRU output + full obs
        return x.squeeze() if obs.dim() == 2 else x, hidden

    def forward_with_episode_resets(self, obs: Tensor, dones: Tensor) -> Tuple[Tensor, None]:
        """Step-by-step GRU forward that zeros h for done envs after each step.
        obs:   [T, B, obs_dim], dones: [T, B, 1] float (1.0 where episode ended)."""
        T, B, _ = obs.shape
        phys = obs[..., self.CMD_DIM + self.PHASE_DIM:]  # [T, B, 58]
        h = None
        enc_list = []
        for t in range(T):
            enc, h = self.history_enc(phys[t:t+1], h)    # [1, B, hidden_dim]
            enc_list.append(enc)
            h = h * (1.0 - dones[t].unsqueeze(0))        # zero h for done envs; next step starts fresh
        x = torch.cat(enc_list, dim=0)                   # [T, B, hidden_dim]
        return self.mapper(torch.cat((x, obs), dim=-1)), None


class MLPActorNetwork(nn.Module):
    """MLP-only actor for use with observation history stacking (historyInput_=True).
    Input: obs_dim = num_history_frames * single_obs_dim (e.g. 8*66=528).
    No hidden state — forward() returns (action, None) to match RecurrentActorNetwork interface."""

    def __init__(self, obs_dim, act_dim, cfg):
        super(MLPActorNetwork, self).__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim

        self.net = ppo_module.MLP(shape=cfg['architecture'],
                                  actionvation_fn=nn.LeakyReLU,
                                  input_size=obs_dim,
                                  output_size=act_dim)
        self.init_weights(self.modules)
        self.hidden_shape = None
        self.input_shape  = [obs_dim]
        self.output_shape = [act_dim]

    @staticmethod
    def init_weights(modules):
        for m in modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('leaky_relu'))

    def forward(self, obs: torch.Tensor,
                hidden: Optional[Tensor] = None) -> Tuple[Tensor, None]:
        if obs.dim() == 3:
            T, B, D = obs.shape
            return self.net(obs.reshape(T * B, D)), None
        return self.net(obs), None


class RecurrentValueNetwork(nn.Module):
    def __init__(self, obs_dim, cfg):
        super(RecurrentValueNetwork, self).__init__()
        self.obs_dim = obs_dim

        self.history_enc = nn.GRU(input_size=obs_dim,
                                  hidden_size=cfg["history_encoder"]["hidden_dim"],
                                  num_layers=cfg["history_encoder"]["num_layers"])
        self.mapper = ppo_module.MLP(shape=cfg['mapper']['architecture'],
                                     actionvation_fn=nn.LeakyReLU,
                                     input_size=cfg["history_encoder"]["hidden_dim"],
                                     output_size=1)
        self.init_weights(self.modules)
        self.hidden_shape = None
        self.input_shape = [obs_dim]
        self.output_shape = [1]

    @staticmethod
    def init_weights(modules):
        for m in modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('leaky_relu'))
            if isinstance(m, nn.GRU):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.orthogonal_(param.data, gain=nn.init.calculate_gain('sigmoid'))

    def forward(self, obs, hidden=None):
        x = obs.unsqueeze(0) if obs.dim() == 2 else obs

        x, hidden = self.history_enc(x, hidden)
        x = self.mapper(x)
        return x.squeeze() if obs.dim() == 2 else x, hidden


class RecurrentActor(ppo_module.Actor):
    def __init__(self, net, dist, device='cpu'):
        super(RecurrentActor, self).__init__(net, dist, device)
        self.hidden = self.architecture.hidden_shape

    def reset(self):
        self.hidden = self.architecture.hidden_shape

    def reset_hidden_for_dones(self, dones):
        """Zero out hidden state for environments whose episode just ended."""
        if self.hidden is not None:
            done_mask = torch.from_numpy(dones.astype(bool)).to(self.device)  # [N]
            self.hidden = self.hidden.clone()
            self.hidden[:, done_mask, :] = 0.0

    def sample(self, obs):
        self.action_mean, self.hidden = self.architecture(obs, self.hidden)
        self.action_mean = self.action_mean.cpu().numpy()
        actions, log_prob = self.distribution.sample(self.action_mean)
        return actions, log_prob

    def evaluate(self, obs, actions, dones=None):
        if obs.dim() == 3 and dones is not None and hasattr(self.architecture, 'forward_with_episode_resets'):
            self.action_mean, _ = self.architecture.forward_with_episode_resets(obs, dones)
        else:
            self.action_mean, _ = self.architecture(obs)
        self.action_mean = self.action_mean.reshape(-1, *self.action_shape)
        return self.distribution.evaluate(self.action_mean, actions)


class RecurrentCritic(ppo_module.Critic):
    def __init__(self, net, device='cpu'):
        super(RecurrentCritic, self).__init__(net, device)
        self.hidden = self.architecture.hidden_shape

    def reset(self):
        self.hidden = self.architecture.hidden_shape

    def predict(self, obs):
        with torch.no_grad():
            value, self.hidden = self.architecture(obs, self.hidden)
        return value.detach()

    def evaluate(self, obs):
        value, _ = self.architecture(obs)
        return value.reshape(-1, 1)


# Phase-grouped reward accumulation. jumpPhase_ convention (trainManager.hpp): 0=Stand, 1=Push,
# 2=Flight, 3=Land — matches train/debug.py's PHASE_NAMES. Index N_PHASES is reserved for the
# "all steps, unfiltered" aggregate (i.e. what ENV/reward_mean used to approximate, except this one
# is a genuine mean over every step of every env in the rollout, not a last-step-only snapshot).
_PHASE_NAMES = ['stand', 'push', 'flight', 'land']
_N_PHASES = len(_PHASE_NAMES)
_ALL_KEY = 'all'


class _PhaseRewardAccumulator:
    """Running per-(phase, reward-term) sum/sumsq/count across an evaluate() rollout, built
    directly from env.wrapper.rewardInfo()/phaseInfo() (bypassing pandas in the hot loop — a
    DataFrame per step is wasteful when we only need a running sum here)."""

    def __init__(self):
        self._names = None   # reward term names, fixed order, 'reward_sum' excluded
        self._sum = None      # (N_PHASES+1, n_terms)
        self._sumsq = None    # (N_PHASES+1, n_terms)
        self._count = None    # (N_PHASES+1,)

    def add_step(self, env):
        raw = env.wrapper.rewardInfo()          # list[dict[str,float]], len == num_envs
        phases = env.get_phase_info()           # (num_envs,) int, same instant as `raw`

        if self._names is None:
            self._names = [k for k in raw[0].keys() if k != 'reward_sum']
            n_terms = len(self._names)
            self._sum = np.zeros((_N_PHASES + 1, n_terms))
            self._sumsq = np.zeros((_N_PHASES + 1, n_terms))
            self._count = np.zeros(_N_PHASES + 1)

        vals = np.array([[d[k] for k in self._names] for d in raw])  # (num_envs, n_terms)

        self._sum[_N_PHASES] += vals.sum(axis=0)
        self._sumsq[_N_PHASES] += np.square(vals).sum(axis=0)
        self._count[_N_PHASES] += vals.shape[0]

        for p in range(_N_PHASES):
            mask = phases == p
            if mask.any():
                v = vals[mask]
                self._sum[p] += v.sum(axis=0)
                self._sumsq[p] += np.square(v).sum(axis=0)
                self._count[p] += v.shape[0]

    def result(self):
        """Returns {'names': [...], 'mean': {phase_label: {term: float}}, 'std': {...},
        'count': {phase_label: float}} — phase_label in _PHASE_NAMES + ['all']."""
        if self._names is None:
            return {'names': [], 'mean': {}, 'std': {}, 'count': {}}
        count_safe = np.maximum(self._count, 1.0)[:, None]
        mean = self._sum / count_safe
        var = np.maximum(self._sumsq / count_safe - np.square(mean), 0.0)
        std = np.sqrt(var)
        labels = _PHASE_NAMES + [_ALL_KEY]
        return {
            'names': self._names,
            'mean': {labels[i]: dict(zip(self._names, mean[i])) for i in range(_N_PHASES + 1)},
            'std':  {labels[i]: dict(zip(self._names, std[i]))  for i in range(_N_PHASES + 1)},
            'count': {labels[i]: float(self._count[i]) for i in range(_N_PHASES + 1)},
        }


def evaluate(models, env, cfg, max_step=100, sleep_time=0.):
    env.turn_on_visualization()
    reward_acc = _PhaseRewardAccumulator()

    if isinstance(models["actor"], ppo_module.MLP):
        for _ in range(max_step):
            with torch.no_grad():
                time.sleep(sleep_time)
                fs = time.time()
                ot = env.observe(False)
                at = models["actor"](torch.from_numpy(ot).cpu())
                rt, terminal = env.step(at.cpu().detach().numpy())
                reward_acc.add_step(env)
                fe = time.time()
                duration = cfg['environment']['control_dt'] - (fe - fs)
                if duration > 0.:
                    time.sleep(duration)
    elif (isinstance(models["actor"], RecurrentPatternNetwork) or
          isinstance(models["actor"], RecurrentActorNetwork) or
          isinstance(models["actor"], MLPActorNetwork)):
        ht = models["actor"].hidden_shape
        for _ in range(max_step):
            with torch.no_grad():
                time.sleep(sleep_time)
                fs = time.time()
                ot = env.observe(False)
                if isinstance(ot, Tuple):
                    ot = ot[0]
                at, ht = models["actor"](torch.from_numpy(ot).cpu(), ht)
                if at.dim() == 1:
                    at = at.unsqueeze(0)
                rt, terminal = env.step(at.cpu().detach().numpy())
                reward_acc.add_step(env)
                if ht is not None:
                    ht = ht.clone()
                    ht[:, terminal.astype(bool), :] = 0.0
                fe = time.time()
                duration = cfg['environment']['control_dt'] - (fe - fs)
                if duration > 0.:
                    time.sleep(duration)

    env.turn_off_visualization()
    return reward_acc.result()


class RecurrentRolloutStorage(ppo_storage.RolloutStorage):

    def compute_returns(self, last_values, critic, gamma, lam):
        last_values = last_values.unsqueeze(-1)
        super(RecurrentRolloutStorage, self).compute_returns(last_values, critic, gamma, lam)

    def mini_batch_generator_inorder(self, num_mini_batches):
        batch_size = self.num_envs * self.num_transitions_per_env
        env_batch_size = self.num_envs // num_mini_batches

        for batch_id in range(num_mini_batches):
            yield self.actor_obs_tc[:, batch_id * env_batch_size:(batch_id + 1) * env_batch_size], \
                self.critic_obs_tc[:, batch_id * env_batch_size:(batch_id + 1) * env_batch_size], \
                self.actions_tc[:, batch_id * env_batch_size:(batch_id + 1) * env_batch_size].reshape(-1, self.actions_tc.size(-1)), \
                self.sigma_tc[:, batch_id * env_batch_size:(batch_id + 1) * env_batch_size].reshape(-1, self.sigma_tc.size(-1)), \
                self.mu_tc[:, batch_id * env_batch_size:(batch_id + 1) * env_batch_size].reshape(-1, self.mu_tc.size(-1)), \
                self.values_tc[:, batch_id * env_batch_size:(batch_id + 1) * env_batch_size].reshape(-1, 1), \
                self.advantages_tc[:, batch_id * env_batch_size:(batch_id + 1) * env_batch_size].reshape(-1, 1), \
                self.returns_tc[:, batch_id * env_batch_size:(batch_id + 1) * env_batch_size].reshape(-1, 1), \
                self.actions_log_prob_tc[:, batch_id * env_batch_size:(batch_id + 1) * env_batch_size].reshape(-1, 1)


class RecurrentRolloutStorageActorOnly(ppo_storage.RolloutStorage):

    def mini_batch_generator_inorder(self, num_mini_batches):
        batch_size = self.num_envs * self.num_transitions_per_env
        env_batch_size = self.num_envs // num_mini_batches

        for batch_id in range(num_mini_batches):
            sl = slice(batch_id * env_batch_size, (batch_id + 1) * env_batch_size)
            yield self.actor_obs_tc[:, sl], \
                self.critic_obs_tc[:, sl].reshape(-1, self.critic_obs_tc.size(-1)), \
                self.actions_tc[:, sl].reshape(-1, self.actions_tc.size(-1)), \
                self.sigma_tc[:, sl].reshape(-1, self.sigma_tc.size(-1)), \
                self.mu_tc[:, sl].reshape(-1, self.mu_tc.size(-1)), \
                self.values_tc[:, sl].reshape(-1, 1), \
                self.advantages_tc[:, sl].reshape(-1, 1), \
                self.returns_tc[:, sl].reshape(-1, 1), \
                self.actions_log_prob_tc[:, sl].reshape(-1, 1)


if __name__ == '__main__':
    # GRU test
    nl = 1
    ne = 128
    ns = 400
    ob_dim = 56
    hidden_dim = 32

    model = nn.GRU(input_size=ob_dim,
                   hidden_size=hidden_dim,
                   num_layers=nl)

    # batched version: network update
    ot = torch.zeros((ns, ne, ob_dim))
    h_t = model(ot, None)

    # un-batched version: collecting data - single forward
    ot = torch.zeros((1, ne, ob_dim))
    h_prev = torch.zeros((nl, ne, hidden_dim))
    h_t = model(ot, h_prev)

    # chunk-cat test
    tt = torch.arange(16).reshape((2, 2, 4))
    tt_start = tt

    tt = torch.chunk(tt, 4, dim=-1)
    tt = torch.cat(tt, dim=1)

    tt = torch.chunk(tt, 4, dim=1)
    tt = torch.cat(tt, dim=-1)

    # graph test
    config = {'history_encoder': {'hidden_dim': 64, 'num_layers': 2},
              'mapper': {'architecture': [256, 256], 'output_dim': 32},
              'pattern_encoder': {'hidden_dim': 8, 'num_layers': 1},
              'motor_net': {'architecture': [32]}}
    graph = RecurrentPatternNetwork(obs_dim=ob_dim, act_dim=12, cfg=config)

    ot = torch.zeros((ns, ne, ob_dim))
    act = graph(ot)

    ht_h = torch.zeros((config['history_encoder']['num_layers'], ne, config["history_encoder"]["hidden_dim"]))
    ht_p = torch.zeros((config['pattern_encoder']['num_layers'], 4 * ne, config["pattern_encoder"]["hidden_dim"]))
    act, h = graph(ot, (ht_h, ht_p))

    # actor test
    import os
    task_path = os.path.dirname(os.path.realpath(__file__)) + "/.."
    home_path = task_path + "/../../../.."

    from ruamel.yaml import YAML, dump, RoundTripDumper
    cfg = YAML().load(open(task_path + "/cfg.yaml", 'r'))

    from raisimGymTorch.env.RaisimGymVecEnv import RaisimGymVecEnv as VecEnv
    from raisimGymTorch.env.bin.rsg_raibot import RaisimGymEnv
    env = VecEnv(RaisimGymEnv(home_path + "/rsc", dump(cfg['environment'], Dumper=RoundTripDumper)))

    from raisimGymTorch.env.bin.rsg_raibot import NormalSampler
    actor = RecurrentActor(RecurrentPatternNetwork(obs_dim=ob_dim, act_dim=12, cfg=config),
                           ppo_module.MultivariateGaussianDiagonalCovariance(12, ne, 1.0, NormalSampler(12), 1),
                           device='cpu')

    obs_storage = np.zeros((ns, ne, ob_dim), dtype=np.float32)
    act_storage = np.zeros((ns, ne, 12), dtype=np.float32)
    with torch.no_grad():
        for i in range(ns):
            obs = torch.zeros((ne, ob_dim))
            act, action_log_std = actor.sample(obs)

            obs_storage[i] = obs
            act_storage[i] = act

    actor.evaluate(torch.from_numpy(obs_storage), torch.from_numpy(act_storage))

    # view and reshape test
    ot = torch.arange(32).reshape((2, 4, 4))
    # ots = ot[:, :2].view(-1, 4)
    ots = ot[:, :2].reshape(-1, 4)
