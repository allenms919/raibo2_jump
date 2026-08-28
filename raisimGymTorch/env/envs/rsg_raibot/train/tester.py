#!/usr/bin/env python3
"""
tester.py — free-running policy playback for raibo2 vertical jump.

Unlike debug.py (train/eval-focused, short episodes, per-episode height/vx/vy override), this is a
single long episode meant for watching the trained jump behavior itself: the success terminal is
disabled so the FSM just keeps cycling Stand->Push->Flight->Land->Stand->..., and there is no
automatic termination at all (07-31) — fall/flip/timeout/CROUCH_TOO_LOW/etc. never stop the step
loop or reset the env; env.step() keeps running through them exactly as if they hadn't happened
(they're printed once, informationally, on the transition into that condition). The *only* way an
episode ends is you pressing 'r'.

The randomly-timed Stand->Push jump command is disabled: the robot stays in Stand indefinitely until
you press '1' to force Push yourself (force_jump_phase() also drives jumpToggle_/jumpToggleTimer_
now — 07-30 — so the actor's jump-command signal and the automatic Land->Stand transition both work
correctly under a forced Push, letting you watch many jumps back-to-back in one continuous episode).
Push->Flight->Land->Stand remain physics-driven (foot contact conditions / jump-toggle expiry), so
once you trigger Push the rest of the cycle plays out naturally.

Height/vx/vy commands can be changed live, at any point during the run (not just between episodes —
there is no "between episodes" here) — see the h/x/y controls below. This takes effect immediately
(env.set_command_live(), 07-30), unlike set_fixed_command() which only applies at the next reset().

Usage:
    python tester.py -w /path/to/full_14900.pt
    python tester.py -w /path/to/full_14900.pt --max-time 100

Controls (works over SSH — no pynput needed):
    SPACE       — pause / resume
    0 / 1 / 2 / 3 — force jump phase to Stand / Push / Flight / Land (applies before the next step)
    h<val>+Enter  — set height command live (e.g. type h0.8 then Enter)
    x<val>+Enter  — set vx command live    (e.g. type x0.5 or x-0.3 then Enter)
    y<val>+Enter  — set vy command live    (e.g. type y0.0 then Enter)
    r           — reset now (the only way an episode ends)
    q           — quit

After 'r':
    SPACE or r  — start the next episode
    q           — quit
"""

import os
import sys
import time
import argparse
import threading
import signal
import itertools

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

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

input_field      = None   # 'h', 'x', or 'y' while accumulating a value; None otherwise
input_buffer     = []     # chars accumulated for the active field
pending_h_cmd    = None   # float or None; consumed by the main loop after one use
pending_vx_cmd   = None
pending_vy_cmd   = None

PHASE_NAMES    = ['Stand', 'Push', 'Flight', 'Land']
N_PHASES       = 4
JOINT_NAMES = [
    'LF-HAA', 'LF-HFE', 'LF-KFE',
    'RF-HAA', 'RF-HFE', 'RF-KFE',
    'LH-HAA', 'LH-HFE', 'LH-KFE',
    'RH-HAA', 'RH-HFE', 'RH-KFE',
]
_PHASE_COLORS  = ['tab:gray', 'tab:orange', 'tab:blue', 'tab:green']

# Motor hardware torque-speed curve (MOR — motor operating range), matching
# robot/robotParameter.hpp's motor::getUpperTorqueBoundAtSpeed()/getSaturatedTorqueAtMotorSpeed()
# exactly (07-23 symmetric model) — same as debug.py's copy of this (07-30), kept in sync by hand
# since there's no shared module between the two scripts. See debug.py's copy for the full derivation
# comment: flat +80 Nm to speed=20, taper through 0 at speed=30, to -80 Nm by speed=40, flat beyond —
# this is the *upper* torque bound vs. signed speed; the *lower* bound is its point-mirror.
_MOTOR_SPEED_KNEE  = 20.0  # rad/s
_MOTOR_SPEED_MAX   = 30.0  # rad/s (torque reaches 0 here)
_MOTOR_TORQUE_MAX  = 80.0  # Nm
_MOTOR_SLOPE       = _MOTOR_TORQUE_MAX / (_MOTOR_SPEED_MAX - _MOTOR_SPEED_KNEE)  # 8.0 Nm per rad/s
_MOTOR_PLOT_SPEED_RANGE = 45.0  # rad/s — domain to draw the MOR lines over (curve is flat beyond ±40)


def _motor_upper_torque_bound(speed):
    raw = _MOTOR_TORQUE_MAX - _MOTOR_SLOPE * (speed - _MOTOR_SPEED_KNEE)
    return np.minimum(_MOTOR_TORQUE_MAX, np.maximum(-_MOTOR_TORQUE_MAX, raw))


def _motor_lower_torque_bound(speed):
    return -_motor_upper_torque_bound(-speed)


def _draw_mor_lines(ax, **kwargs):
    """Draws the full MOR boundary (upper + lower torque bound vs. signed speed) across all four
    quadrants on the given axes."""
    style = dict(color='red', linewidth=0.8, linestyle='--', alpha=0.5)
    style.update(kwargs)
    s = np.linspace(-_MOTOR_PLOT_SPEED_RANGE, _MOTOR_PLOT_SPEED_RANGE, 400)
    ax.plot(s, _motor_upper_torque_bound(s), **style)
    style_no_label = dict(style)
    style_no_label.pop('label', None)
    ax.plot(s, _motor_lower_torque_bound(s), **style_no_label)


def _phase_spans(phases, t):
    """Contiguous phase segments (t_start, t_end, phase_idx) for axvspan background shading."""
    spans = []
    start = 0
    for i in range(1, len(phases) + 1):
        if i == len(phases) or phases[i] != phases[start]:
            spans.append((t[start], t[i - 1] + control_dt, phases[start]))
            start = i
    return spans


# ── torque-speed figures (per-joint, signed, full four-quadrant MOR — matches debug.py, 07-30) ────
def _log_torque_speed(writer, ep_torques, ep_speeds, ep_phases, episode):
    torques = np.array(ep_torques)  # (T, 12)
    speeds  = np.array(ep_speeds)   # (T, 12)
    phases  = np.array(ep_phases)   # (T,)

    fig, axes = plt.subplots(4, 3, figsize=(12, 14))
    fig.suptitle(f'Episode {episode} — Torque-Speed per Joint', fontsize=11)

    for j in range(12):
        row, col = j // 3, j % 3
        ax = axes[row, col]
        for p, color in enumerate(_PHASE_COLORS):
            mask = phases == p
            if mask.any():
                ax.scatter(speeds[mask, j], torques[mask, j],
                           c=color, s=5, alpha=0.6, label=PHASE_NAMES[p])
        _draw_mor_lines(ax)
        ax.axhline(0, color='gray', linewidth=0.5, alpha=0.5)
        ax.axvline(0, color='gray', linewidth=0.5, alpha=0.5)
        ax.set_title(JOINT_NAMES[j], fontsize=9)
        ax.set_xlabel('Speed (rad/s)', fontsize=7)
        ax.set_ylabel('Torque (Nm)',   fontsize=7)
        ax.tick_params(labelsize=6)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc='upper right', fontsize=8, markerscale=2)

    plt.tight_layout()
    writer.add_figure('tester/torque_speed_per_joint', fig, global_step=episode)
    writer.flush()
    plt.close(fig)


def _log_torque_speed_combined(writer, ep_torques, ep_speeds, ep_phases, episode):
    torques = np.array(ep_torques)  # (T, 12)
    speeds  = np.array(ep_speeds)   # (T, 12)
    phases  = np.array(ep_phases)   # (T,)
    phases_rep = np.repeat(phases, 12)  # (T*12,) — one phase label per (speed,torque) point

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.suptitle(f'Episode {episode} — Torque-Speed, All Joints', fontsize=11)

    for p, color in enumerate(_PHASE_COLORS):
        mask = phases_rep == p
        if mask.any():
            ax.scatter(speeds.flatten()[mask], torques.flatten()[mask],
                       c=color, s=4, alpha=0.4, label=PHASE_NAMES[p])
    _draw_mor_lines(ax, label='motor limit (MOR)')
    ax.axhline(0, color='gray', linewidth=0.5, alpha=0.5)
    ax.axvline(0, color='gray', linewidth=0.5, alpha=0.5)
    ax.set_xlabel('Speed (rad/s)')
    ax.set_ylabel('Torque (Nm)')
    ax.legend(fontsize=8, markerscale=2)

    plt.tight_layout()
    writer.add_figure('tester/torque_speed_all_joints', fig, global_step=episode)
    writer.flush()
    plt.close(fig)


def _log_torque_speed_vs_time(writer, ep_torques, ep_speeds, ep_phases, episode):
    torques = np.array(ep_torques)  # (T, 12)
    speeds  = np.array(ep_speeds)   # (T, 12)
    phases  = np.array(ep_phases)   # (T,)
    t = np.arange(len(phases)) * control_dt
    spans = _phase_spans(phases, t)
    phase_handles = [Patch(facecolor=_PHASE_COLORS[p], alpha=0.15, label=PHASE_NAMES[p])
                     for p in range(N_PHASES)]

    def _grid(data, ylabel, tag, title):
        fig, axes = plt.subplots(4, 3, figsize=(12, 14))
        fig.suptitle(f'Episode {episode} — {title}', fontsize=11)
        for j in range(12):
            row, col = j // 3, j % 3
            ax = axes[row, col]
            for t0, t1, p in spans:
                ax.axvspan(t0, t1, color=_PHASE_COLORS[p], alpha=0.15, linewidth=0)
            ax.plot(t, data[:, j], color='black', linewidth=1.0)
            ax.set_title(JOINT_NAMES[j], fontsize=9)
            ax.set_xlabel('Time (s)', fontsize=7)
            ax.set_ylabel(ylabel, fontsize=7)
            ax.tick_params(labelsize=6)
        fig.legend(handles=phase_handles, loc='upper right', fontsize=8)
        plt.tight_layout()
        writer.add_figure(tag, fig, global_step=episode)
        plt.close(fig)

    _grid(torques, 'Torque (Nm)',   'tester/torque_time_per_joint', 'Torque vs Time per Joint')
    _grid(speeds,  'Speed (rad/s)', 'tester/speed_time_per_joint',  'Speed vs Time per Joint')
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
        global input_field, input_buffer, pending_h_cmd, pending_vx_cmd, pending_vy_cmd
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

                # ── value-input mode: accumulating digits for an active h/x/y field ────────
                if input_field is not None:
                    if ch in '0123456789.-':
                        input_buffer.append(ch)
                        sys.stdout.write(ch)
                        sys.stdout.flush()
                    elif ch in ('\r', '\n'):
                        raw = ''.join(input_buffer)
                        try:
                            val = float(raw)
                            if input_field == 'h':
                                pending_h_cmd = val
                                sys.stdout.write(f'\n  h  → {val:.2f} m\n')
                            elif input_field == 'x':
                                pending_vx_cmd = val
                                sys.stdout.write(f'\n  vx → {val:+.2f} m/s\n')
                            elif input_field == 'y':
                                pending_vy_cmd = val
                                sys.stdout.write(f'\n  vy → {val:+.2f} m/s\n')
                        except ValueError:
                            sys.stdout.write(f'\n  [{raw!r} invalid — ignored]\n')
                        input_buffer.clear()
                        input_field = None
                        sys.stdout.flush()
                    elif ch == '\x7f':  # backspace
                        if input_buffer:
                            input_buffer.pop()
                            sys.stdout.write('\b \b')
                            sys.stdout.flush()
                    elif ch == '\x1b':  # Escape — cancel field input
                        input_buffer.clear()
                        input_field = None
                        sys.stdout.write('\n  [cancelled]\n')
                        sys.stdout.flush()
                    continue

                # ── normal controls ─────────────────────────────────────────────────────
                if ch == ' ':
                    paused = not paused
                    sys.stdout.write(
                        f"\n[kbd] {'PAUSED — press SPACE to resume' if paused else 'RESUMED'}\n")
                    sys.stdout.flush()
                elif ch in ('0', '1', '2', '3'):
                    phase_override = int(ch)
                    sys.stdout.write(f"\n[kbd] force phase -> {PHASE_NAMES[phase_override]}\n")
                    sys.stdout.flush()
                elif ch in ('h', 'H'):
                    input_field = 'h'
                    input_buffer.clear()
                    sys.stdout.write('\n  h  : ')
                    sys.stdout.flush()
                elif ch in ('x', 'X'):
                    input_field = 'x'
                    input_buffer.clear()
                    sys.stdout.write('\n  vx : ')
                    sys.stdout.flush()
                elif ch in ('y', 'Y'):
                    input_field = 'y'
                    input_buffer.clear()
                    sys.stdout.write('\n  vy : ')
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
                     help='fixed height command (m) for the start of the run — overrides the '
                          'checkpoint\'s saved randomize/fixed_h; can still be changed live with the '
                          'h<val>+Enter control. vx/vy start from the checkpoint\'s fixed_vx/fixed_vy')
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

# Live command state (07-30): None until the operator actually commits a h/x/y field (or --height is
# passed) — until then the checkpoint's own saved randomize/fixed_h config applies untouched, same as
# before this feature existed. The first live commit seeds whichever of the other two dimensions
# haven't been touched yet from the checkpoint's fixed_vx/fixed_vy (fixed_h if --height wasn't given
# either) — set_command_live()/setFixedCommand() always take h/vx/vy together, so a partial update
# can't be sent without deciding something for the untouched dimensions.
cur_h_cmd  = args.height   # None unless --height was passed
cur_vx_cmd = None
cur_vy_cmd = None
if args.height is not None:
    _fixed_vx = weight_cfg['environment']['command'].get('fixed_vx', 0.0)
    _fixed_vy = weight_cfg['environment']['command'].get('fixed_vy', 0.0)
    cur_vx_cmd, cur_vy_cmd = _fixed_vx, _fixed_vy
    env.set_fixed_command(args.height, _fixed_vx, _fixed_vy)  # takes effect at the first reset() below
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
print(f"max_time: {args.max_time:.1f} s  ({n_steps} steps @ {control_dt} s) — env-internal TIMEOUT threshold "
      f"only; the step loop itself no longer stops on any terminal, see below")
print(f"TensorBoard: tensorboard --logdir runs --port 6006  (writing to {tb_log_dir}/)")
print("  -> per-episode torque/speed plots appear under the IMAGES tab, indexed by episode number")
print("\nControls: SPACE=pause/resume   0/1/2/3=force Stand/Push/Flight/Land   "
      "h/x/y<val>+Enter=set command   r=reset now   q=quit")
print("No automatic termination — fall/flip/timeout/etc. never stop the run; only 'r' resets.\n")

env.turn_on_visualization()
env.reset()

episode = 0
while not quit_flag:
    episode += 1
    hidden      = None
    prev_phase  = -1
    prev_done   = False   # tracks done[0] transitions so the terminal notice prints once, not every step
    ep_times, ep_torques, ep_speeds, ep_phases_ts = [], [], [], []

    print(f"{'─'*40}")
    print(f"Episode {episode}")

    # No automatic termination (07-31): fall/flip/timeout/etc. no longer end the step loop at all —
    # only a manual 'r' (manual_reset) or 'q' (quit_flag) does. env.step() keeps running fine
    # regardless of done[0] (set_auto_reset(False) already means the env is never silently reset out
    # from under us; done[0] here is purely informational, not something env.step() requires acting
    # on). Unbounded step counter (itertools.count()) instead of `range(n_steps)` — max_time/n_steps
    # still configure the env's own internal TIMEOUT terminal, but that terminal is now just another
    # ignored `done[0]` reason, not a loop-ending event.
    for step in itertools.count():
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

        if pending_h_cmd is not None or pending_vx_cmd is not None or pending_vy_cmd is not None:
            # First-ever live commit: seed whichever dimension(s) the operator hasn't touched yet
            # from the checkpoint's own fixed_h/fixed_vx/fixed_vy — set_command_live() always takes
            # all three together, so an untouched dimension needs *some* value, not just "leave it".
            if cur_h_cmd  is None: cur_h_cmd  = weight_cfg['environment']['command'].get('fixed_h',  0.8)
            if cur_vx_cmd is None: cur_vx_cmd = weight_cfg['environment']['command'].get('fixed_vx', 0.0)
            if cur_vy_cmd is None: cur_vy_cmd = weight_cfg['environment']['command'].get('fixed_vy', 0.0)
            if pending_h_cmd  is not None: cur_h_cmd  = pending_h_cmd
            if pending_vx_cmd is not None: cur_vx_cmd = pending_vx_cmd
            if pending_vy_cmd is not None: cur_vy_cmd = pending_vy_cmd
            pending_h_cmd = pending_vx_cmd = pending_vy_cmd = None
            env.set_command_live(cur_h_cmd, cur_vx_cmd, cur_vy_cmd)
            print(f"  [cmd] h={cur_h_cmd:.2f} m  vx={cur_vx_cmd:+.2f}  vy={cur_vy_cmd:+.2f}")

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
        tau_j_signed, vel_j_signed = env.get_per_joint_stats_signed()
        contacts = env.get_contact_debug_info()

        ep_times.append(step * control_dt)
        ep_torques.append(tau_j_signed.copy())
        ep_speeds.append(vel_j_signed.copy())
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

        # Informational only (07-31) — no longer ends the loop. Printed once on the not-done->done
        # transition, not every step, since done[0] can stay true indefinitely (e.g. lying flipped
        # keeps re-triggering FLIP every step) or fluctuate (e.g. CROUCH_TOO_LOW clears the moment
        # height recovers above the floor, so it can flip true/false/true again).
        if done[0] and not prev_done:
            reason = env.get_live_jump_done_reason()
            reason_str = {2: "FALL", 3: "TIMEOUT", 4: "FLIP",
                          5: "CROUCH_TOO_LOW", 6: "PUSH_TIMEOUT",
                          7: "FLIGHT_TOO_SHORT",
                          8: "NOT_STABLE_IN_TOGGLE"}.get(reason, f"UNKNOWN({reason})")
            print(f"  [terminal condition at step {step}: {reason_str} — continuing, press 'r' to reset]")
        prev_done = bool(done[0])

    if ep_torques:
        _log_torque_speed(writer, ep_torques, ep_speeds, ep_phases_ts, episode)
        _log_torque_speed_combined(writer, ep_torques, ep_speeds, ep_phases_ts, episode)
        _log_torque_speed_vs_time(writer, ep_torques, ep_speeds, ep_phases_ts, episode)
        print(f"  Logged episode {episode} torque/speed plots to TensorBoard.")

    if quit_flag:
        break

    waiting_for_next = True
    print("  Press SPACE or 'r' to reset and continue, 'q' to quit...")
    while waiting_for_next and not quit_flag:
        time.sleep(0.05)

    if quit_flag:
        break
    env.reset()  # once fixed (via --height or a live h/x/y commit), randomize_ stays false — no need to reapply

writer.close()
env.turn_off_visualization()
print("Finished.")
