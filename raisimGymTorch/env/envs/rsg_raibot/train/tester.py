#!/usr/bin/env python3
"""
tester.py — free-running policy playback for raibo2 vertical jump.

Unlike debug.py (train/eval-focused, short episodes, per-episode height/vx/vy override), this is a
single long episode meant for watching the trained jump behavior itself: the success terminal is
disabled so the FSM just keeps cycling Stand->Push->Flight->Land->Stand->..., and the env is never
auto-reset — only a fall/flip/timeout ends the step loop, and even then the sim is left exactly as
it stopped until you press a key to reset. No height/vx/vy command controls; the checkpoint's own
saved command config applies for the whole run.

The randomly-timed Stand->Push jump command is also disabled: the robot stays in Stand indefinitely
until you press '1' to force Push yourself. Push->Flight->Land->Stand remain physics-driven (foot
contact conditions), so once you trigger Push the rest of the cycle plays out naturally.

Usage:
    python tester.py -w /path/to/full_14900.pt
    python tester.py -w /path/to/full_14900.pt --max-time 100

Controls (works over SSH — no pynput needed):
    SPACE       — pause / resume
    0 / 1 / 2 / 3 — force jump phase to Stand / Push / Flight / Land (applies before the next step)
    r           — end the episode now (as if it had just terminated)
    q           — quit

After a fall / flip / timeout (or manual 'r'):
    SPACE or r  — reset and start the next episode
    q           — quit
"""

import os
import sys
import time
import argparse
import threading
import signal

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ruamel.yaml import YAML, dump, RoundTripDumper
from raisimGymTorch.env.RaisimGymVecEnv import RaisimGymVecEnv as VecEnv
from raisimGymTorch.env.bin.rsg_raibot import RaisimGymEnv
from raisimGymTorch.env.envs.rsg_raibot.train.model import RecurrentActorNetwork, MLPActorNetwork

# ── keyboard control (tty/termios — works over SSH) ───────────────────────────
paused           = False
manual_reset     = False
quit_flag        = False
phase_override   = None   # int 0-3 once set by keypress; consumed by the main loop after one use
waiting_for_next = False  # True between episodes; blocks main loop until SPACE/r/q

PHASE_NAMES    = ['Stand', 'Push', 'Flight', 'Land']
_PHASE_COLORS  = ['tab:gray', 'tab:orange', 'tab:blue', 'tab:green']
_TORQUE_LIMIT  = 87.0   # Nm    — clip threshold in basic_joint_torque
_SPEED_LIMIT   = 28.5   # rad/s — clip threshold in basic_joint_speed

# Motor hardware torque-speed curve: flat 80 Nm up to 20 rad/s, then linearly
# down to 0 Nm at 30 rad/s.
_MOTOR_SPEED_KNEE  = 20.0  # rad/s
_MOTOR_SPEED_MAX   = 30.0  # rad/s
_MOTOR_TORQUE_MAX  = 80.0  # Nm
_MOTOR_LIMIT_SPEEDS  = [0.0, _MOTOR_SPEED_KNEE, _MOTOR_SPEED_MAX]
_MOTOR_LIMIT_TORQUES = [_MOTOR_TORQUE_MAX, _MOTOR_TORQUE_MAX, 0.0]


def _log_episode_plots(writer, times, torques, speeds, phases, episode):
    """Logs three phase-colored scatter figures for one episode to TensorBoard's IMAGES tab:
    torque-vs-time, speed-vs-time, torque-vs-speed. Values are max-over-12-joints per step
    (from env.get_joint_stats()), so each point is one control step."""
    times   = np.asarray(times)
    torques = np.asarray(torques)
    speeds  = np.asarray(speeds)
    phases  = np.asarray(phases)

    def _phase_scatter(ax, x, y):
        for p, color in enumerate(_PHASE_COLORS):
            mask = phases == p
            if mask.any():
                ax.scatter(x[mask], y[mask], c=color, s=6, alpha=0.7, label=PHASE_NAMES[p])
        ax.legend(fontsize=8, markerscale=2)

    fig, ax = plt.subplots(figsize=(9, 4))
    _phase_scatter(ax, times, torques)
    ax.axhline(_TORQUE_LIMIT, color='red', linewidth=0.8, linestyle='--', alpha=0.5)
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Max joint torque (Nm)')
    ax.set_title(f'Episode {episode} — Torque vs Time')
    plt.tight_layout()
    writer.add_figure('tester/torque_time', fig, global_step=episode)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    _phase_scatter(ax, times, speeds)
    ax.axhline(_SPEED_LIMIT, color='red', linewidth=0.8, linestyle='--', alpha=0.5)
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Max joint speed (rad/s)')
    ax.set_title(f'Episode {episode} — Speed vs Time')
    plt.tight_layout()
    writer.add_figure('tester/speed_time', fig, global_step=episode)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    _phase_scatter(ax, speeds, torques)
    ax.plot(_MOTOR_LIMIT_SPEEDS, _MOTOR_LIMIT_TORQUES,
            color='red', linewidth=0.8, linestyle='--', alpha=0.5)
    ax.set_xlim(left=0); ax.set_ylim(bottom=0)
    ax.set_xlabel('Speed (rad/s)'); ax.set_ylabel('Torque (Nm)')
    ax.set_title(f'Episode {episode} — Torque vs Speed')
    plt.tight_layout()
    writer.add_figure('tester/torque_speed', fig, global_step=episode)
    plt.close(fig)

    writer.flush()


def _start_keyboard_listener():
    if not sys.stdin.isatty():
        print("[warn] stdin is not a TTY — keyboard control disabled.")
        return
    try:
        import tty
        import termios
    except ImportError:
        print("[warn] tty/termios not available — keyboard control disabled.")
        return

    def _reader():
        global paused, manual_reset, quit_flag, phase_override, waiting_for_next
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while not quit_flag:
                ch = sys.stdin.read(1)

                if waiting_for_next:
                    if ch in (' ', 'r', 'R'):
                        waiting_for_next = False
                        sys.stdout.write('\n[kbd] continuing...\n')
                        sys.stdout.flush()
                    elif ch in ('q', 'Q'):
                        quit_flag = True
                        waiting_for_next = False
                        sys.stdout.write('\n[kbd] quit\n')
                        sys.stdout.flush()
                    continue

                if ch == ' ':
                    paused = not paused
                    sys.stdout.write(
                        f"\n[kbd] {'PAUSED — press SPACE to resume' if paused else 'RESUMED'}\n")
                    sys.stdout.flush()
                elif ch in ('0', '1', '2', '3'):
                    phase_override = int(ch)
                    sys.stdout.write(f"\n[kbd] force phase -> {PHASE_NAMES[phase_override]}\n")
                    sys.stdout.flush()
                elif ch in ('r', 'R'):
                    manual_reset = True
                    sys.stdout.write("\n[kbd] ending episode now\n")
                    sys.stdout.flush()
                elif ch in ('q', 'Q'):
                    quit_flag = True
                    sys.stdout.write("\n[kbd] quit requested\n")
                    sys.stdout.flush()
                elif ch == '\x03':          # Ctrl+C
                    quit_flag = True
                    signal.raise_signal(signal.SIGINT)
        except Exception:
            pass
        finally:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
            except Exception:
                pass

    t = threading.Thread(target=_reader, daemon=True)
    t.start()


_start_keyboard_listener()

# ── argument parsing ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="raibo2 vertical jump — free-running tester")
parser.add_argument('-w', '--weight', required=True, help='path to .pt weight file')
parser.add_argument('-c', '--cfg',    required=False, default=None,
                     help='path to current cfg.yaml (used for server_port; overridden by -p)')
parser.add_argument('-p', '--port',   required=False, default=None, type=int,
                     help='RaisimUnity server port (overrides saved cfg and -c cfg)')
parser.add_argument('--max-time', required=False, default=100.0, type=float,
                     help='episode length in seconds before a timeout terminal fires (default: 100)')
parser.add_argument('--height', '-ht', required=False, default=None, type=float,
                     help='fixed height command (m) for every episode this run — overrides the '
                          'checkpoint\'s saved randomize/fixed_h; vx/vy stay whatever the checkpoint set')
args = parser.parse_args()
weight_path = args.weight

if not os.path.isfile(weight_path):
    sys.exit(f"[error] weight file not found: {weight_path}")

weight_dir       = os.path.dirname(os.path.abspath(weight_path))
iteration_number = weight_path.rsplit('/', 1)[-1].rsplit('_', 1)[-1].rsplit('.', 1)[0]

# ── config ────────────────────────────────────────────────────────────────────
task_path = os.path.dirname(os.path.realpath(__file__)) + "/.."
home_path = task_path + "/../../../.."

weight_cfg_path = os.path.join(weight_dir, "cfg.yaml")
weight_cfg = YAML().load(open(weight_cfg_path, 'r'))
weight_cfg['environment']['num_envs']    = 1
weight_cfg['environment']['num_threads'] = 1
weight_cfg['environment']['render']      = True
weight_cfg['environment']['max_time']    = args.max_time
if args.port is not None:
    weight_cfg['environment']['server_port'] = args.port
elif args.cfg is not None:
    if not os.path.isfile(args.cfg):
        sys.exit(f"[error] cfg.yaml not found: {args.cfg}")
    cur_cfg = YAML().load(open(args.cfg, 'r'))
    weight_cfg['environment']['server_port'] = cur_cfg['environment']['server_port']

control_dt = weight_cfg['environment']['control_dt']
n_steps    = int(weight_cfg['environment']['max_time'] / control_dt)

# ── environment ───────────────────────────────────────────────────────────────
env     = VecEnv(RaisimGymEnv(home_path + "/rsc", dump(weight_cfg['environment'], Dumper=RoundTripDumper)))
ob_dim  = env.num_obs
act_dim = env.num_acts

env.load_scaling(os.path.join(weight_dir, "scale"), iteration_number, tester=True)
env.set_disable_success_terminal(True)
env.set_disable_auto_jump_command(True)
env.set_auto_reset(False)

if args.height is not None:
    # set_fixed_command() sets randomize_=false, so sampleCommand() short-circuits before ever
    # checking vx_override — pass the checkpoint's own fixed_vx/fixed_vy through explicitly so
    # vx/vy still match what the checkpoint was actually trained/tested with.
    _fixed_vx = weight_cfg['environment']['command'].get('fixed_vx', 0.0)
    _fixed_vy = weight_cfg['environment']['command'].get('fixed_vy', 0.0)
    env.set_fixed_command(args.height, _fixed_vx, _fixed_vy)
    print(f"[cmd] fixed height override: h={args.height:.2f} m  "
          f"(vx={_fixed_vx:+.2f}  vy={_fixed_vy:+.2f}, from checkpoint cfg)")

# ── policy ────────────────────────────────────────────────────────────────────
if weight_cfg.get('environment', {}).get('flags', {}).get('observation_history_input', False):
    policy = MLPActorNetwork(ob_dim, act_dim, weight_cfg['mlp_net']['actor'])
else:
    policy = RecurrentActorNetwork(ob_dim, act_dim, weight_cfg['recurrent_net']['actor'])
policy.load_state_dict(
    torch.load(weight_path, map_location='cpu')['actor_architecture_state_dict'])
policy.eval()

# ── TensorBoard writer ────────────────────────────────────────────────────────
tb_log_dir = f"runs/tester_iter_{iteration_number}"
writer = SummaryWriter(log_dir=tb_log_dir)

# ── main loop ─────────────────────────────────────────────────────────────────
print(f"\nWeight  : {weight_path}")
print(f"Iter    : {iteration_number}")
print(f"ob_dim  : {ob_dim}    act_dim : {act_dim}")
print(f"max_time: {args.max_time:.1f} s  ({n_steps} steps @ {control_dt} s)")
print(f"TensorBoard: tensorboard --logdir runs --port 6006  (writing to {tb_log_dir}/)")
print("  -> per-episode torque/speed plots appear under the IMAGES tab, indexed by episode number")
print("\nControls: SPACE=pause/resume   0/1/2/3=force Stand/Push/Flight/Land   r=end episode   q=quit")
print("After a terminal: SPACE or r=reset & continue, q=quit\n")

env.turn_on_visualization()
env.reset()

episode = 0
while not quit_flag:
    episode += 1
    hidden     = None
    prev_phase = -1
    ep_times, ep_torques, ep_speeds, ep_phases_ts = [], [], [], []

    print(f"{'─'*40}")
    print(f"Episode {episode}")

    for step in range(n_steps):
        if quit_flag:
            break

        while paused and not quit_flag and not manual_reset:
            time.sleep(0.05)

        if manual_reset:
            manual_reset = False
            print(f"\n  [step {step:5d}] manual end — episode stopped")
            break

        if phase_override is not None:
            env.force_jump_phase(phase_override)
            phase_override = None

        obs = env.observe(False)
        obs = obs[0] if isinstance(obs, tuple) else obs
        with torch.no_grad():
            action, hidden = policy(torch.from_numpy(obs).float(), hidden)
            if action.dim() == 1:
                action = action.unsqueeze(0)

        t0 = time.time()
        reward, done = env.step(action.cpu().numpy())
        step_time = time.time() - t0

        phase = env.get_jump_phase()
        max_torque, max_speed = env.get_joint_stats()
        contacts = env.get_contact_debug_info()

        ep_times.append(step * control_dt)
        ep_torques.append(max_torque)
        ep_speeds.append(max_speed)
        ep_phases_ts.append(phase)

        if phase != prev_phase:
            print(f"  → Phase {phase} ({PHASE_NAMES[phase]})")
            prev_phase = phase

        contact_str = f"  contacts: {contacts}" if contacts else ""
        print(f"    step {step:5d}  |  t={step * control_dt:6.2f}s  |  reward {reward[0]:+.4f}  "
              f"τ_max {max_torque:5.1f} Nm  ω_max {max_speed:5.1f} rad/s{contact_str}")

        slack = control_dt - step_time
        if slack > 0:
            time.sleep(slack)

        if done[0]:
            reason = env.get_live_jump_done_reason()
            reason_str = {2: "FALL", 3: "TIMEOUT", 4: "FLIP",
                          5: "CROUCH_TOO_LOW", 6: "PUSH_TIMEOUT",
                          7: "FLIGHT_TOO_SHORT", 8: "LAND_TIMEOUT"}.get(reason, f"UNKNOWN({reason})")
            print(f"  Terminal at step {step}  |  reason: {reason_str}")
            break
    else:
        print(f"  Reached {n_steps} steps without a fall/flip/timeout terminal.")

    if ep_torques:
        _log_episode_plots(writer, ep_times, ep_torques, ep_speeds, ep_phases_ts, episode)
        print(f"  Logged episode {episode} torque/speed plots to TensorBoard.")

    if quit_flag:
        break

    waiting_for_next = True
    print("  Press SPACE or 'r' to reset and continue, 'q' to quit...")
    while waiting_for_next and not quit_flag:
        time.sleep(0.05)

    if quit_flag:
        break
    env.reset()

writer.close()
env.turn_off_visualization()
print("Finished.")
