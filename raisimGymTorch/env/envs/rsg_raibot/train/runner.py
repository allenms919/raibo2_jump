from ruamel.yaml import YAML, dump, RoundTripDumper
from raisimGymTorch.env.RaisimGymVecEnv import RaisimGymVecEnv as VecEnv
from raisimGymTorch.helper.raisim_gym_helper import *
from raisimGymTorch.env.bin.rsg_raibot import NormalSampler
from raisimGymTorch.env.bin.rsg_raibot import RaisimGymEnv
import os
import sys
import math
import time
import raisimGymTorch.algo.ppo.module as ppo_module
import raisimGymTorch.algo.ppo.storage as ppo_storage
import raisimGymTorch.algo.ppo.ppo as PPO
import torch.nn as nn
import numpy as np
import torch
import datetime
import argparse
from raisimGymTorch.env.envs.rsg_raibot.train.model import *
from raisimGymTorch.env.envs.rsg_raibot.util.alert_callback import alert_callback

# task specification
task_name = "raibot2_vertical_jump"

# configuration
parser = argparse.ArgumentParser()
parser.add_argument('-m', '--mode', help='set mode either train or test', type=str, default='train')
parser.add_argument('-w', '--weight', help='pre-trained weight path', type=str, default='')
parser.add_argument('-j', '--output_jit', help='output torch jit model', type=bool, default=False)
args = parser.parse_args()
mode = args.mode
weight_path = args.weight

# check if gpu is available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# directories
task_path = os.path.dirname(os.path.realpath(__file__)) + "/.."
home_path = task_path + "/../../../.."

# config
cfg = YAML().load(open(task_path + "/cfg.yaml", 'r'))

# test mode
if mode == "test":
    if weight_path == "":
        print("Can't find trained weight, please provide a trained weight with --weight switch\n")
        sys.exit()
    cfg['environment']['num_envs'] = 1

# create environment from the configuration file
env = VecEnv(RaisimGymEnv(home_path + "/rsc", dump(cfg['environment'], Dumper=RoundTripDumper)))
env.seed(cfg['seed'])

# shortcuts
ob_dim = env.num_obs
act_dim = env.num_acts
vob_dim = env.num_v_obs
num_threads = cfg['environment']['num_threads']

# testing
if mode == "test":
    iteration_number = weight_path.rsplit('/')[-1].rsplit('_')[-1].rsplit('.')[0]
    _cfg = YAML().load(open('/'.join(weight_path.rsplit('/')[:-1]) + "/cfg.yaml", 'r'))
    if _cfg['environment']['flags'].get('observation_history_input', False):
        loaded_graph = MLPActorNetwork(ob_dim, act_dim, _cfg['mlp_net']['actor'])
    else:
        loaded_graph = RecurrentActorNetwork(ob_dim, act_dim, _cfg['recurrent_net']['actor'])
    loaded_graph.load_state_dict(torch.load(weight_path)['actor_architecture_state_dict'])
    env.load_scaling('/'.join(weight_path.rsplit('/')[:-1]) + "/scale", iteration_number, tester=True)
    if args.output_jit:
        output_jit(weight_path, {"actor": loaded_graph})
    else:
        rew_info = evaluate({"actor": loaded_graph}, env, _cfg, max_step=2000, sleep_time=0.01)
    sys.exit()

# Training
n_steps = math.floor(cfg['environment']['max_time'] / cfg['environment']['control_dt'])
total_steps = n_steps * env.num_envs

avg_rewards = []

# Explicit wandb logging sections for the phase-grouped reward stats (user-specified, 2026-07-18).
# 'all' holds the always-active cmd_*/basic_* terms; each phase section holds only its own
# ph{N}_* terms, except 'push' which also gets the torque/speed-effort terms specifically (the
# standing torque-usage priority — see claude/summary.md) even though they're not push-gated in the
# code. Update this alongside cfg.yaml's reward: block whenever a reward term is added/removed/
# renamed, per CLAUDE.md's two-places rule.
# basic_joint_torqueSpeed (07-20/07-23) removed 07-27, superseded back to separate
# basic_joint_torque/basic_joint_speed plus the new basic_peak_pdTorque (renamed/reshaped basic_MOR 08-01).
# ph1_push_torque_imbalance_leg/type both removed 07-27 (superseded by basic_joint_symmetry);
# _type revived 07-28 (07-27-06-22-17 showed it's not fully redundant with basic_joint_symmetry —
# see claude/summaries/0727.md); _leg removed entirely 08-12 (had stayed dead/commented-out since 07-27).
# ph0_stand_foot_contact/ph3_land_foot_contact removed 08-04, folded into basic_foot_contact (also
# now active in Push) — see trainManager.hpp's updateReward()/cfg.yaml.
# basic_battery_limit added 08-19: soft substitute for the now-disabled battery water-filling action
# clip (raibotController.hpp's advance()) — grouped alongside basic_MOR in both 'all' and 'push'
# (same effort-constraint pairing 'push' already gives basic_MOR), since it's the same kind of
# motor/battery-budget shaping term.
_WANDB_REWARD_SECTIONS = {
    'all': ['cmd_angular', 'basic_joint_torque', 'basic_joint_speed', 'basic_joint_accel', 'basic_MOR',
            'basic_battery_limit', 'basic_smoothness', 'basic_haa_pos', 'basic_hfe_pos', 'basic_kfe_pos',
            'basic_orientation', 'basic_roll_pitch', 'basic_drift', 'basic_foot_slip',
            'basic_joint_symmetry', 'basic_foot_contact'],
    'push': ['ph1_push_vert_vel_aligned', 'ph1_push_vert_accel_aligned', 'ph1_push_crouch',
             'basic_joint_torque', 'basic_joint_speed', 'basic_joint_accel', 'basic_MOR',
             'basic_battery_limit', 'ph1_push_torque_imbalance_type'],
    'flight': ['ph2_flight_vel'],
}

actor = RecurrentActor(MLPActorNetwork(ob_dim, act_dim, cfg['mlp_net']['actor']),
                       ppo_module.MultivariateGaussianDiagonalCovariance(act_dim, env.num_envs, 1.0,
                                                                         NormalSampler(act_dim), cfg['seed']),
                       device)
critic = ppo_module.Critic(ppo_module.MLP(cfg['recurrent_net']['critic']['architecture'], nn.LeakyReLU, vob_dim, 1),
                           device)
storage = RecurrentRolloutStorageActorOnly(
    env.num_envs, n_steps, actor.obs_shape, critic.obs_shape, actor.action_shape, device)

saver = ConfigurationSaver(log_dir=home_path + "/data/" + task_name,
                           save_items=[task_path + "/cfg.yaml", task_path + "/Environment.hpp",
                                       task_path + "/raibotController.hpp", task_path + "/trainManager.hpp",
                                       task_path + "/train/runner.py", task_path + "/commandCurriculum.hpp"])

ppo = PPO.PPO(actor=actor,
              critic=critic,
              storage=storage,
              num_envs=cfg['environment']['num_envs'],
              num_transitions_per_env=n_steps,
              num_learning_epochs=16,
              gamma=0.996,
              lam=0.95,
              num_mini_batches=2,
              entropy_coef=5e-3,
              device=device,
              log_dir=saver.data_dir,
              shuffle_batch=False,
              writer='wandb')

if ppo.writer.writer == 'wandb':
    ppo.writer.wrapper.init(project=task_name, config=cfg, dir=saver.data_dir)
    ppo.writer.wrapper.watch(actor.architecture, log_freq=1000)

if mode == 'retrain':
    load_param(weight_path, env, actor, critic, ppo.optimizer, saver.data_dir)

actor.compile(mode='default')
critic.compile(mode='default')
torch.set_float32_matmul_precision('high')

for update in range(100000):
    start = time.time()
    env.reset(), ppo.reset()
    reward_ll_sum = 0
    done_sum = 0
    average_dones = 0.

    # actual training
    for step in range(n_steps):
        actor_obs, critic_obs = env.observe()
        action = ppo.act(actor_obs)
        reward, dones = env.step(action)
        ppo.step(value_obs=critic_obs, rews=reward, dones=dones)
        done_sum = done_sum + np.sum(dones)
        reward_ll_sum = reward_ll_sum + np.sum(reward)

    # take st step to get value obs
    actor_obs, critic_obs = env.observe()
    ppo.update(actor_obs=actor_obs, value_obs=critic_obs, log_this_iteration=update % 10 == 0, update=update)
    average_ll_performance = reward_ll_sum / total_steps
    average_dones = done_sum / total_steps
    avg_rewards.append(average_ll_performance)

    actor.update()
    actor.distribution.enforce_minimum_std((torch.ones(act_dim)*0.2).to(device))

    env.curriculum_callback()
    alert_callback(ppo.writer.writer, update, average_ll_performance)

    end = time.time()

    if update % 10 == 0:
        ppo.writer.log({"ENV/reward_sum": average_ll_performance,
                        "ENV/avg_dones": average_dones}, step=update)

    print('----------------------------------------------------')
    print('{:>6}th iteration'.format(update))
    print('{:<40} {:>6}'.format("average ll reward: ", '{:0.10f}'.format(average_ll_performance)))
    print('{:<40} {:>6}'.format("dones: ", '{:0.6f}'.format(average_dones)))
    print('{:<40} {:>6}'.format("time elapsed in this iteration: ", '{:6.4f}'.format(end - start)))
    print('{:<40} {:>6}'.format("fps: ", '{:6.0f}'.format(total_steps / (end - start))))
    print('{:<40} {:>6}'.format("real time factor: ", '{:6.0f}'.format(total_steps / (end - start)
                                                                       * cfg['environment']['control_dt'])))
    print('std: ')
    print(np.exp(actor.distribution.std.cpu().detach().numpy()))
    print('----------------------------------------------------\n')

    # Eval block after PPO update: full_N.pt is the policy after iter N's gradient step.
    if update % cfg['environment']['eval_every_n'] == 0:
        print("Visualizing and evaluating the current policy")
        state_dicts = {**actor.state_dict(), **critic.state_dict(),
                       'optimizer_state_dict': ppo.optimizer.state_dict()}
        torch.save(state_dicts, saver.data_dir+"/full_"+str(update)+'.pt')
        loaded_graph = MLPActorNetwork(ob_dim, act_dim, cfg['mlp_net']['actor'])
        loaded_graph.load_state_dict(
            torch.load(saver.data_dir + "/full_" + str(update) + '.pt')['actor_architecture_state_dict'])

        env.reset()
        env.clear_curriculum_buffers()
        reward_stats = evaluate({"actor": loaded_graph}, env, cfg, max_step=2 * n_steps)
        pre_stats = env.curriculum_stats()   # limits the eval ran at — printed below
        env.advance_curriculum_limits()
        post_stats = env.curriculum_stats()  # limits after advancement — written to CSV/wandb

        # Append updated command limits for this iteration to the cumulative limits log.
        _limits_path = saver.data_dir + "/command_limits.csv"
        if not os.path.exists(_limits_path):
            with open(_limits_path, 'w') as _f:
                _f.write("iteration,lim_h,lim_px,lim_nx,lim_py,lim_ny,h_rate,px_rate,nx_rate,py_rate,ny_rate,success_rate,takeoff_vz,land_rate\n")
        with open(_limits_path, 'a') as _f:
            _f.write("{},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f}\n".format(
                update,
                pre_stats["lim_h"],  pre_stats["lim_px"], pre_stats["lim_nx"],
                pre_stats["lim_py"], pre_stats["lim_ny"],
                pre_stats["h_rate"], pre_stats["px_rate"], pre_stats["nx_rate"],
                pre_stats["py_rate"], pre_stats["ny_rate"],
                pre_stats["eval_success_rate"],
                pre_stats["takeoff_vz"], pre_stats["land_rate"]))
        ppo.writer.log({"Curriculum/eval_" + k: v for k, v in post_stats.items()}, step=update)
        print('{:<40} {:>6}'.format("eval success_rate / total: ",
              '{:.3f} / {:5.0f}'.format(pre_stats["eval_success_rate"],
                                        pre_stats["eval_total"])))
        print('{:<40} {:>6}'.format("h_rate / lim_h: ",
              '{:.3f} / {:.2f}'.format(pre_stats["h_rate"],
                                       pre_stats["lim_h"])))
        print('{:<40} {:>6}'.format("px_rate / lim_px: ",
              '{:.3f} / {:.2f}'.format(pre_stats["px_rate"],
                                       pre_stats["lim_px"])))
        print('{:<40} {:>6}'.format("nx_rate / lim_nx: ",
              '{:.3f} / {:.2f}'.format(pre_stats["nx_rate"],
                                       pre_stats["lim_nx"])))
        print('{:<40} {:>6}'.format("py_rate / lim_py: ",
              '{:.3f} / {:.2f}'.format(pre_stats["py_rate"],
                                       pre_stats["lim_py"])))
        print('{:<40} {:>6}'.format("ny_rate / lim_ny: ",
              '{:.3f} / {:.2f}'.format(pre_stats["ny_rate"],
                                       pre_stats["lim_ny"])))
        print('{:<40} {:>6}'.format("land_rate / takeoff_vz: ",
              '{:.3f} / {:.2f}'.format(pre_stats["land_rate"],
                                       pre_stats["takeoff_vz"])))

        # Per-phase reward mean/std, accumulated over every step of every env across the whole
        # 2*n_steps eval rollout (see model.py's _PhaseRewardAccumulator) — 'all' is the genuine
        # full-rollout aggregate (replaces the old single-last-step-snapshot ENV/reward_mean/std);
        # stand/push/flight/land are masked to steps where that env was actually in that phase.
        # Which terms get logged under which section is the explicit _WANDB_REWARD_SECTIONS map.
        _wandb_reward_log = {}
        for _label, _terms in _WANDB_REWARD_SECTIONS.items():
            for _term in _terms:
                if _term in reward_stats['mean'][_label]:
                    _wandb_reward_log[f"ENV/reward_mean/{_label}/{_term}"] = reward_stats['mean'][_label][_term]
                    _wandb_reward_log[f"ENV/reward_std/{_label}/{_term}"]  = reward_stats['std'][_label][_term]
        for _label in ['stand', 'push', 'flight', 'land', 'all']:
            _wandb_reward_log[f"ENV/reward_sample_count/{_label}"] = reward_stats['count'][_label]
        ppo.writer.log(_wandb_reward_log, step=update)

        env.reset(), ppo.reset()
        env.save_scaling(saver.data_dir + "/scale", str(update))
