#!/usr/bin/env python3
"""
debug.py — single-environment policy debugger for raibo2 vertical jump.

Usage:
    python debug.py -w /path/to/full_1200.pt

Controls (works over SSH — no pynput needed):
    SPACE      — pause / resume  (or advance to next episode when waiting)
    r          — force-reset current episode
    q          — quit

Between episodes:
    h<val>+Enter  — set height (e.g. type h0.8 then Enter)
    x<val>+Enter  — set vx    (e.g. type x0.5 or x-0.3 then Enter)
    y<val>+Enter  — set vy    (e.g. type y0.0 then Enter)
    <val>+Space   — confirm value and immediately continue
    SPACE         — continue with no override (random from curriculum)
    Esc           — cancel current field input

TensorBoard:
    tensorboard --logdir runs --port 6006
    (data written to runs/debug_iter_<N>/ in the current working directory)
"""

import os
import sys
import math
import time
import csv
import collections
import argparse
import threading
import signal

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
paused            = False
manual_reset      = False
quit_flag         = False
waiting_for_space = False   # True between episodes; blocks main loop
input_field       = None    # 'h', 'x', or 'y' while accumulating a value
input_buffer      = []      # chars accumulated for the active field
pending_h_cmd     = None    # float or None
pending_vx_cmd    = None
pending_vy_cmd    = None

def _start_keyboard_listener():
    """Read single keypresses from stdin without requiring Enter.
    Uses tty.setcbreak() — works over SSH, no external dependencies."""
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
        global paused, manual_reset, quit_flag
        global waiting_for_space, input_field, input_buffer
        global pending_h_cmd, pending_vx_cmd, pending_vy_cmd
        fd  = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while not quit_flag:
                ch = sys.stdin.read(1)

                # ── inter-episode input ───────────────────────────────────────
                if waiting_for_space:
                    if input_field is None:
                        # field-select mode: waiting for h/x/y, SPACE, or r
                        if ch in ('h', 'H'):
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
                        elif ch == ' ':
                            waiting_for_space = False
                            sys.stdout.write('\n')
                            sys.stdout.flush()
                        elif ch in ('q', 'Q'):
                            quit_flag = True
                            waiting_for_space = False
                            sys.stdout.write('\n[kbd] quit\n')
                            sys.stdout.flush()
                    else:
                        # value-input mode: accumulating digits for active field
                        if ch in '0123456789.-':
                            input_buffer.append(ch)
                            sys.stdout.write(ch)
                            sys.stdout.flush()
                        elif ch in ('\r', '\n', ' '):
                            # Enter → confirm, stay in field-select
                            # Space → confirm and immediately continue
                            raw = ''.join(input_buffer)
                            try:
                                val = float(raw)
                                if input_field == 'h':
                                    pending_h_cmd  = val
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
                            if ch == ' ':
                                waiting_for_space = False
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

                # ── during episode: normal controls ──────────────────────────
                else:
                    if ch == ' ':
                        paused = not paused
                        sys.stdout.write(
                            f"\n[kbd] {'PAUSED — press SPACE to resume' if paused else 'RESUMED'}\n")
                        sys.stdout.flush()
                    elif ch == 'r':
                        manual_reset = True
                        sys.stdout.write("\n[kbd] reset requested\n")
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

# ── constants ─────────────────────────────────────────────────────────────────
PHASE_NAMES         = ['Stand', 'Push', 'Flight', 'Land']
N_PHASES            = 4

JOINT_NAMES = [
    'LF-HAA', 'LF-HFE', 'LF-KFE',
    'RF-HAA', 'RF-HFE', 'RF-KFE',
    'LH-HAA', 'LH-HFE', 'LH-KFE',
    'RH-HAA', 'RH-HFE', 'RH-KFE',
]
_PHASE_COLORS  = ['tab:gray', 'tab:orange', 'tab:blue', 'tab:green']
_TORQUE_LIMIT  = 87.0   # Nm  — clip threshold in basic_joint_torque
_SPEED_LIMIT   = 28.5   # rad/s — clip threshold in basic_joint_speed

# Motor hardware torque-speed curve: flat 80 Nm up to 20 rad/s, then linearly
# down to 0 Nm at 30 rad/s.
_MOTOR_SPEED_KNEE  = 20.0  # rad/s
_MOTOR_SPEED_MAX   = 30.0  # rad/s
_MOTOR_TORQUE_MAX  = 80.0  # Nm
_MOTOR_LIMIT_SPEEDS  = [0.0, _MOTOR_SPEED_KNEE, _MOTOR_SPEED_MAX]
_MOTOR_LIMIT_TORQUES = [_MOTOR_TORQUE_MAX, _MOTOR_TORQUE_MAX, 0.0]


def _motor_ceiling(speed_abs):
    """Same flat-80/taper-20->30 curve as robot/robotParameter.hpp's getSaturatedTorqueAtMotorSpeed()."""
    if speed_abs <= _MOTOR_SPEED_KNEE:
        return _MOTOR_TORQUE_MAX
    if speed_abs < _MOTOR_SPEED_MAX:
        return _MOTOR_TORQUE_MAX * (_MOTOR_SPEED_MAX - speed_abs) / (_MOTOR_SPEED_MAX - _MOTOR_SPEED_KNEE)
    return 0.0

# joint-type index groups within the 12-dim [LF,RF,LH,RH]x[HAA,HFE,KFE] ordering
_HAA_IDX = [0, 3, 6, 9]
_HFE_IDX = [1, 4, 7, 10]
_KFE_IDX = [2, 5, 8, 11]

def _torque_imbalance_stats(tau):
    """tau: (12,) |torque| array in JOINT_NAMES order. Candidate raw values for
    basic_torque_imbalance_leg / basic_torque_imbalance_type (see 0712 design discussion)."""
    haa, hfe, kfe = tau[_HAA_IDX], tau[_HFE_IDX], tau[_KFE_IDX]
    haa_mean, hfe_mean, kfe_mean = float(haa.mean()), float(hfe.mean()), float(kfe.mean())
    return dict(
        var_haa=float(haa.var()), var_hfe=float(hfe.var()), var_kfe=float(kfe.var()),
        var_leg=float((haa.var() + hfe.var() + kfe.var()) / 3.0),
        var_type=float(np.var([haa_mean, hfe_mean, kfe_mean])),
        haa_mean=haa_mean, hfe_mean=hfe_mean, kfe_mean=kfe_mean)

def _print_torque_imbalance(imbal_sums, counts, ep):
    print(f"\n{'─'*70}")
    print(f"  Episode {ep} — Torque Imbalance Candidates (mean per step; Nm / Nm²)")
    print(f"{'─'*70}")
    for p in range(N_PHASES):
        n = counts[p]
        label = f"[{PHASE_NAMES[p]}]"
        if n == 0:
            print(f"  {label:<10s}  (never entered)")
            continue
        s = imbal_sums[p]
        print(f"  {label:<10s}  var_haa={s['var_haa']/n:7.2f}  var_hfe={s['var_hfe']/n:7.2f}  "
              f"var_kfe={s['var_kfe']/n:7.2f}  var_leg={s['var_leg']/n:7.2f}  "
              f"var_type={s['var_type']/n:7.2f}   "
              f"(haaμ={s['haa_mean']/n:5.2f}  hfeμ={s['hfe_mean']/n:5.2f}  kfeμ={s['kfe_mean']/n:5.2f})")
    print(f"{'─'*70}\n")

# ── argument parsing ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="raibo2 vertical jump debugger")
parser.add_argument('-w', '--weight', required=True, help='path to .pt weight file')
parser.add_argument('-c', '--cfg',    required=False, default=None,
                    help='path to current cfg.yaml (used for server_port; overridden by -p)')
parser.add_argument('-p', '--port',   required=False, default=None, type=int,
                    help='RaisimUnity server port (overrides saved cfg and -c cfg)')
parser.add_argument('-m', '--mode',   required=False, default='normal',
                    choices=['normal', 'ref_trajectory', 'play'],
                    help='normal: standard debug; ref_trajectory: record joint angles; '
                         'play: replay joint angles from --ref CSV instead of policy')
parser.add_argument('--ref',          required=False, default=None,
                    help='path to ref_traj CSV file (required for --mode play)')
args = parser.parse_args()
weight_path = args.weight
mode        = args.mode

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
if args.port is not None:
    weight_cfg['environment']['server_port'] = args.port
elif args.cfg is not None:
    if not os.path.isfile(args.cfg):
        sys.exit(f"[error] cfg.yaml not found: {args.cfg}")
    cur_cfg = YAML().load(open(args.cfg, 'r'))
    weight_cfg['environment']['server_port'] = cur_cfg['environment']['server_port']

control_dt = weight_cfg['environment']['control_dt']
n_steps    = math.floor(weight_cfg['environment']['max_time'] / control_dt)

# ── environment ───────────────────────────────────────────────────────────────
env     = VecEnv(RaisimGymEnv(home_path + "/rsc", dump(weight_cfg['environment'], Dumper=RoundTripDumper)))
ob_dim  = env.num_obs
act_dim = env.num_acts

env.load_scaling(os.path.join(weight_dir, "scale"), iteration_number, tester=True)

# [DEBUG: cmd-tracking]
_vob_loaded = False
_vob_scale_vx = _vob_off_vx = _vob_scale_vy = _vob_off_vy = _vob_scale_vz = _vob_off_vz = 0.0
_vob_scale_h  = _vob_off_h  = 0.0
_vob_mean_path = os.path.join(weight_dir, "scale", f"vob_mean{iteration_number}.csv")
_vob_var_path  = os.path.join(weight_dir, "scale", f"vob_var{iteration_number}.csv")
if os.path.exists(_vob_mean_path) and os.path.exists(_vob_var_path):
    _v_mean = np.loadtxt(_vob_mean_path, dtype=np.float32)
    _v_var  = np.loadtxt(_vob_var_path,  dtype=np.float32)
    env.wrapper.setValueObStatistics(_v_mean, _v_var, float(1e5))
    # V2: privileged obs no longer lives in actor obs — it's the valueOb tail [ob_dim : ob_dim+18]:
    # body_lin_vel [ob_dim+0:ob_dim+3], world frame (gv_(0:3) directly — matches ph1/ph2 reward terms,
    # which track gv_[0]/gv_[1]/gv_[2] directly rather than the body-frame rotated bodyLinearVel_) —
    # body_height [ob_dim+3], foot_grf [ob_dim+4:ob_dim+16], jump phase 2-bit Gray code
    # [ob_dim+16:ob_dim+18] (critic-only, 07-15 — actor gets no phase info at all; not read here)
    _vob_scale_vx = float(np.sqrt(_v_var[ob_dim + 0] + 1e-8));  _vob_off_vx = float(_v_mean[ob_dim + 0])
    _vob_scale_vy = float(np.sqrt(_v_var[ob_dim + 1] + 1e-8));  _vob_off_vy = float(_v_mean[ob_dim + 1])
    _vob_scale_vz = float(np.sqrt(_v_var[ob_dim + 2] + 1e-8));  _vob_off_vz = float(_v_mean[ob_dim + 2])
    _vob_scale_h  = float(np.sqrt(_v_var[ob_dim + 3] + 1e-8));  _vob_off_h  = float(_v_mean[ob_dim + 3])
    _vob_loaded = True
else:
    print("[warn] vob scaling not found — command tracking disabled")
# [/DEBUG: cmd-tracking]

# ── per-episode torque/imbalance CSV: one file per debug.py run (timestamped at startup),
# overwritten after every episode — see main loop ─────────────────────────────
episode_torque_csv = os.path.join(weight_dir, f'episode_torque_{time.strftime("%Y%m%d_%H%M%S")}.csv')
_TORQUE_CSV_HEADER = ['step', 'max_torque_Nm', 'max_speed_rad_s', 'reward',
                      'var_haa', 'var_hfe', 'var_kfe', 'var_leg',
                      'haa_mean', 'hfe_mean', 'kfe_mean', 'var_type', 'contacts']

# [DEBUG 07-21] Per-joint, per-step, SIGNED torque/speed CSV — text-readable log for investigating
# the torque clustering (some points near 80, some near the URDF hard limit ~90.86 Nm). abs()-only
# get_per_joint_stats() can't tell apart the driving quadrant (torque/speed same sign — should be
# clipped to the flat-80/taper-20->30 curve) from the braking/regen quadrant (opposite sign,
# unclipped by design in this simplified motor model, only bounded by the separate URDF limit) —
# same_sign below makes that distinction explicit per joint per step.
perjoint_torque_csv = os.path.join(weight_dir, f'episode_torque_perjoint_{time.strftime("%Y%m%d_%H%M%S")}.csv')
_PERJOINT_CSV_HEADER = ['step', 'phase', 'joint', 'torque_Nm', 'speed_rad_s',
                        'same_sign', 'ceiling_Nm', 'over_ceiling', 'near_urdf_limit']

# Restore command limits
_limits_path = os.path.join(weight_dir, "command_limits.csv")
if os.path.exists(_limits_path):
    _lim_h = _lim_px = _lim_nx = _lim_py = _lim_ny = 0.0
    with open(_limits_path, 'r') as _f:
        for _row in csv.DictReader(_f):
            if int(_row['iteration']) == int(iteration_number):
                _lim_h  = float(_row['lim_h'])
                _lim_px = float(_row['lim_px'])
                _lim_nx = float(_row['lim_nx'])
                _lim_py = float(_row['lim_py'])
                _lim_ny = float(_row['lim_ny'])
                break
    env.set_curriculum_limits(_lim_h, _lim_px, _lim_nx, _lim_py, _lim_ny)
    print(f"Command limits: lim_h={_lim_h:.2f}  lim_px={_lim_px:.2f}  lim_nx={_lim_nx:.2f}  "
          f"lim_py={_lim_py:.2f}  lim_ny={_lim_ny:.2f}")
else:
    print("[warn] command_limits.csv not found — using default limits (all zero)")

# Advance curriculum to match checkpoint iteration
for _ in range(int(iteration_number)):
    env.curriculum_callback()

# ── policy ────────────────────────────────────────────────────────────────────
if weight_cfg.get('environment', {}).get('flags', {}).get('observation_history_input', False):
    policy = MLPActorNetwork(ob_dim, act_dim, weight_cfg['mlp_net']['actor'])
else:
    policy = RecurrentActorNetwork(ob_dim, act_dim, weight_cfg['recurrent_net']['actor'])
policy.load_state_dict(
    torch.load(weight_path, map_location='cpu')['actor_architecture_state_dict'])
policy.eval()

# ── active reward terms ───────────────────────────────────────────────────────
def _coeff_is_nonzero(val):
    if isinstance(val, str) and '>>' in val:
        parts = val.split('>>')
        try:
            return float(parts[0].strip()) != 0.0 or float(parts[1].strip()) != 0.0
        except Exception:
            return True
    try:
        return float(val) != 0.0
    except Exception:
        return True

active_rewards = {
    name for name, val in weight_cfg['environment']['reward'].items()
    if _coeff_is_nonzero(val)
}

# ── per-phase reward accumulation ─────────────────────────────────────────────
def _new_accumulators():
    sums   = {i: collections.defaultdict(float) for i in range(N_PHASES)}
    counts = [0] * N_PHASES
    return sums, counts

def _accumulate(phase, reward_df, sums, counts):
    counts[phase] += 1
    for term, val in reward_df.iloc[0].items():
        if term != 'reward_sum':
            sums[phase][term] += float(val)

def _phase_terms(p):
    prefix = f"ph{p}_"
    phase_terms = sorted(
        t for t in active_rewards
        if t.startswith(prefix) and not t.endswith('_active')
    )
    cmd_terms   = sorted(t for t in active_rewards if t.startswith('cmd_'))
    basic_terms = sorted(t for t in active_rewards if t.startswith('basic_'))
    done_terms  = sorted(t for t in active_rewards if t.startswith('done_')) \
                  if p == N_PHASES - 1 else []
    return phase_terms + cmd_terms + basic_terms + done_terms

def _print_summary(sums, counts, ep):
    print(f"\n{'═'*70}")
    print(f"  Episode {ep} — Per-Phase Reward Summary")
    print(f"  (mean per step of: raw_value × coefficient)")
    print(f"{'═'*70}")
    for p in range(N_PHASES):
        n = counts[p]
        label = f"[{PHASE_NAMES[p]}]"
        if n == 0:
            print(f"\n  {label:<10s}  (never entered)")
            continue
        print(f"\n  {label:<10s}  {n} steps  ({n * control_dt:.2f} s)")
        for term in _phase_terms(p):
            mean_val = sums[p].get(term, 0.0) / n
            print(f"    {term:<46s}  {mean_val:+.6f}")
    print(f"{'═'*70}\n")

# ── torque-speed scatter figure ───────────────────────────────────────────────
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
        ax.plot(_MOTOR_LIMIT_SPEEDS, _MOTOR_LIMIT_TORQUES,
                color='red', linewidth=0.8, linestyle='--', alpha=0.5)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.set_title(JOINT_NAMES[j], fontsize=9)
        ax.set_xlabel('Speed (rad/s)', fontsize=7)
        ax.set_ylabel('Torque (Nm)',   fontsize=7)
        ax.tick_params(labelsize=6)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc='upper right', fontsize=8, markerscale=2)

    plt.tight_layout()
    writer.add_figure('debug/torque_speed_per_joint', fig, global_step=episode)
    writer.flush()
    plt.close(fig)

# All 12 joints overlaid on one shared axes (phase-colored, motor-limit overlay) — same data as
# _log_torque_speed's per-joint grid, but as a single combined scatter so the whole robot's
# torque-speed envelope (and any hardware-limit violations, from any joint) is visible at a glance
# instead of needing to scan 12 subplots. Complements tester.py's combined plot, which only has the
# per-step max-over-joints (loses the other 11 joints' points); this uses the full per-joint data.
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
    ax.plot(_MOTOR_LIMIT_SPEEDS, _MOTOR_LIMIT_TORQUES,
            color='red', linewidth=1.0, linestyle='--', alpha=0.6, label='motor limit')
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel('Speed (rad/s)')
    ax.set_ylabel('Torque (Nm)')
    ax.legend(fontsize=8, markerscale=2)

    plt.tight_layout()
    writer.add_figure('debug/torque_speed_all_joints', fig, global_step=episode)
    writer.flush()
    plt.close(fig)

def _phase_spans(phases, t):
    """Contiguous phase segments (t_start, t_end, phase_idx) for axvspan background shading —
    same convention as _log_body_state."""
    spans = []
    start = 0
    for i in range(1, len(phases) + 1):
        if i == len(phases) or phases[i] != phases[start]:
            spans.append((t[start], t[i - 1] + control_dt, phases[start]))
            start = i
    return spans

# Per-joint torque-vs-time and speed-vs-time, each a 4x3 grid (one subplot per joint) with phase
# shown as shaded background spans (same convention as _log_body_state) rather than point color,
# since these are time series rather than scatters.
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

    _grid(torques, 'Torque (Nm)',   'debug/torque_time_per_joint', 'Torque vs Time per Joint')
    _grid(speeds,  'Speed (rad/s)', 'debug/speed_time_per_joint',  'Speed vs Time per Joint')
    writer.flush()

# ── body-state (height / vertical velocity / vertical acceleration) figures ──
def _log_body_state(writer, heights, vels, phases, episode):
    """heights: (T,) body height above ground (m, world frame); vels: (T,) vertical
    velocity (m/s, world frame, gv_[2]); phases: (T,) phase index per step. Each
    quantity gets its own figure over episode time, with phase regions shaded in
    the background (same _PHASE_COLORS as the torque-speed plot). Acceleration is
    the finite difference of vels."""
    heights = np.array(heights)
    vels    = np.array(vels)
    phases  = np.array(phases)
    accels  = np.zeros_like(vels)
    accels[1:] = (vels[1:] - vels[:-1]) / control_dt

    t = np.arange(len(heights)) * control_dt

    # contiguous phase segments, for axvspan background shading
    spans = []
    start = 0
    for i in range(1, len(phases) + 1):
        if i == len(phases) or phases[i] != phases[start]:
            spans.append((t[start], t[i - 1] + control_dt, phases[start]))
            start = i

    phase_handles = [Patch(facecolor=_PHASE_COLORS[p], alpha=0.15, label=PHASE_NAMES[p])
                     for p in range(N_PHASES)]

    def _plot(y, ylabel, tag):
        fig, ax = plt.subplots(figsize=(10, 3))
        for t0, t1, p in spans:
            ax.axvspan(t0, t1, color=_PHASE_COLORS[p], alpha=0.15, linewidth=0)
        ax.plot(t, y, color='black', linewidth=1.2)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel(ylabel)
        ax.set_title(f'Episode {episode} — {ylabel}')
        ax.legend(handles=phase_handles, loc='upper right', fontsize=7)
        plt.tight_layout()
        writer.add_figure(tag, fig, global_step=episode)
        plt.close(fig)

    _plot(heights, 'Body height (m)',                      'debug/body_height')
    _plot(vels,    'Vertical velocity (m/s, world)',        'debug/body_velocity')
    _plot(accels,  'Vertical acceleration (m/s^2, world)',  'debug/body_acceleration')
    writer.flush()

# ── TensorBoard writer ────────────────────────────────────────────────────────
tb_log_dir = f"runs/debug_iter_{iteration_number}"
writer = SummaryWriter(log_dir=tb_log_dir)
print(f"TensorBoard: tensorboard --logdir runs --port 6006")
print(f"             writing to {tb_log_dir}/")

# ── main loop ─────────────────────────────────────────────────────────────────
print(f"\nWeight  : {weight_path}")
print(f"Iter    : {iteration_number}")
print(f"ob_dim  : {ob_dim}    act_dim : {act_dim}")
print(f"n_steps : {n_steps}  (max_time={weight_cfg['environment']['max_time']} s, "
      f"control_dt={control_dt} s)")
ref_traj_log = []               # joint angles per step; used in ref_trajectory mode
ref_traj_csv = os.path.join(weight_dir, f'ref_traj_{time.strftime("%Y%m%d_%H%M%S")}.csv') \
               if mode == 'ref_trajectory' else None

# ── play mode: load reference trajectory ─────────────────────────────────────
play_traj = None
if mode == 'play':
    if args.ref is None:
        sys.exit("[error] --mode play requires --ref <path/to/ref_traj.csv>")
    if not os.path.isfile(args.ref):
        sys.exit(f"[error] ref trajectory not found: {args.ref}")
    play_traj = []
    with open(args.ref, 'r') as _f:
        for row in csv.DictReader(_f):
            play_traj.append(np.array(
                [float(row[k]) for k in ('a0','a1','a2','a3','a4','a5',
                                         'a6','a7','a8','a9','a10','a11')],
                dtype=np.float32))
    play_traj = np.stack(play_traj)  # (T, 12)

print("Controls: SPACE=pause/resume   r=reset   q=quit")
print("Between episodes: h/x/y<val>+Enter to set, Space to confirm+continue, SPACE=random")
if mode == 'ref_trajectory':
    print(f"Mode    : ref_trajectory — SPACE overwrites {ref_traj_csv}")
if mode == 'play':
    print(f"Mode    : play — replaying {args.ref} ({len(play_traj)} steps); policy unused")
print()

env.turn_on_visualization()
env.reset()

episode     = 0
prev_phase  = -1
global_step = 0   # continuous across all episodes; x-axis for TensorBoard
h_cmd = vx_cmd = vy_cmd = 0.0   # current episode's commands (updated each episode)

while not quit_flag:
    episode   += 1
    hidden     = None
    prev_phase = -1
    already_reset = False  # set True once env.step() auto-resets internally (see done[0] branch below)
    sums, counts = _new_accumulators()
    imbal_sums = {i: collections.defaultdict(float) for i in range(N_PHASES)}
    torque_csv_rows = []
    perjoint_csv_rows = []  # [DEBUG 07-21]

    # [DEBUG: cmd-tracking]
    _flight_vx_sum = 0.0;  _flight_vy_sum = 0.0;  _flight_steps = 0;  _peak_height = 0.0
    # [/DEBUG: cmd-tracking]

    ref_traj_log = []
    ep_torques   = []   # per-step (12,) arrays
    ep_speeds    = []
    ep_phases_ts = []   # phase index per step
    ep_heights   = []   # per-step body height above ground (m)
    ep_vels      = []   # per-step vertical velocity, world frame (m/s) — matches gv_[2]

    # Read initial obs and reverse-normalize to get raw command values
    init_obs = env.observe(False)
    init_obs = init_obs[0] if isinstance(init_obs, tuple) else init_obs
    def _unnorm(idx):
        return float(init_obs[0, idx]) * float(np.sqrt(env.var[idx] + 1e-8)) + float(env.mean[idx])
    h_cmd  = _unnorm(0)
    vx_cmd = _unnorm(1)
    vy_cmd = _unnorm(2)

    print(f"{'─'*40}")
    print(f"Episode {episode}  |  cmd: h={h_cmd:.2f}m  vx={vx_cmd:+.2f}m/s  vy={vy_cmd:+.2f}m/s")

    # Mark episode start in TensorBoard
    writer.add_scalar("debug/episode", episode, global_step)
    writer.flush()

    for step in range(n_steps):
        if quit_flag:
            break

        while paused and not quit_flag and not manual_reset:
            time.sleep(0.05)

        if manual_reset:
            manual_reset = False
            print(f"\n  [step {step:4d}] manual reset — ending episode early")
            break

        obs_raw = env.observe(False)
        obs, vobs = obs_raw if isinstance(obs_raw, tuple) else (obs_raw, None)

        if mode == 'play':
            ref_idx = min(step, len(play_traj) - 1)
            action  = torch.from_numpy(play_traj[ref_idx].reshape(1, -1))
        else:
            with torch.no_grad():
                action, hidden = policy(torch.from_numpy(obs).float(), hidden)
                if action.dim() == 1:
                    action = action.unsqueeze(0)

        if mode == 'ref_trajectory':
            # record the normalized action vector (PD target = action*std + mean);
            # replaying these in play mode reproduces the original torque profile exactly
            ref_traj_log.append(action.cpu().numpy()[0].copy())

        t0 = time.time()
        reward, done = env.step(action.cpu().numpy())
        step_time = time.time() - t0

        reward_df = env.get_reward_info()
        # If this step ended the episode, VectorizedEnvironment::perAgentStep() already auto-reset
        # the env inside env.step() above — the live getters below would return the freshly
        # RSI-sampled NEXT episode's phase/joint-stats/contacts, not this (terminal) step's. Use the
        # last* snapshots (taken in reset_env() before the overwrite) instead in that case.
        if done[0]:
            phase = env.get_last_jump_phase()
            max_torque, max_speed = env.get_last_joint_stats()
            tau_j, vel_j = env.get_last_per_joint_stats()
            contacts = env.get_last_contact_debug_info()
        else:
            phase = env.get_jump_phase()
            max_torque, max_speed = env.get_joint_stats()
            tau_j, vel_j = env.get_per_joint_stats()
            contacts = env.get_contact_debug_info()

            # [DEBUG 07-21] per-joint signed torque/speed — only available live (non-terminal), no
            # "last" signed getter was added since this is diagnostic-only, not a permanent feature.
            tau_signed, vel_signed = env.get_per_joint_stats_signed()
            for _j in range(12):
                _t, _v = float(tau_signed[_j]), float(vel_signed[_j])
                _ceiling = _motor_ceiling(abs(_v))
                _same_sign = (_t * _v) > 0
                perjoint_csv_rows.append([
                    step, phase, JOINT_NAMES[_j], f'{_t:.4f}', f'{_v:.4f}',
                    int(_same_sign), f'{_ceiling:.4f}',
                    int(_same_sign and abs(_t) > _ceiling + 1e-6),
                    int(abs(_t) > 88.0)])
        _accumulate(phase, reward_df, sums, counts)
        _imb = _torque_imbalance_stats(tau_j)
        for _k, _v in _imb.items():
            imbal_sums[phase][_k] += _v

        # ── TensorBoard: joint stats + phase ─────────────────────────────────
        writer.add_scalar("debug/max_joint_torque_Nm",   max_torque, global_step)
        writer.add_scalar("debug/max_joint_speed_rad_s", max_speed,  global_step)
        writer.add_scalar("debug/phase",                 phase,      global_step)
        writer.add_scalar("debug/torque_imbalance_var_leg",  _imb['var_leg'],  global_step)
        writer.add_scalar("debug/torque_imbalance_var_type", _imb['var_type'], global_step)
        writer.flush()
        global_step += 1
        ep_torques.append(tau_j.copy())
        ep_speeds.append(vel_j.copy())
        ep_phases_ts.append(phase)
        # ─────────────────────────────────────────────────────────────────────

        # [DEBUG: cmd-tracking]
        # V2: privileged obs lives in valueOb tail, not actor obs — vx[ob_dim+0], vy[ob_dim+1], vz[ob_dim+2],
        # height[ob_dim+3] (jump phase Gray code at [ob_dim+16:ob_dim+18] not read here — critic-only, actor sees no phase)
        _height = _vel_z = _accel_z = None   # defaults if vob scaling isn't loaded — see print below
        if _vob_loaded and vobs is not None:
            _height = float(vobs[0, ob_dim + 3]) * _vob_scale_h + _vob_off_h
            _vel_z  = float(vobs[0, ob_dim + 2]) * _vob_scale_vz + _vob_off_vz
            _accel_z = (_vel_z - ep_vels[-1]) / control_dt if ep_vels else 0.0
            ep_heights.append(_height)
            ep_vels.append(_vel_z)
            if phase == 2:
                _flight_vx_sum += float(vobs[0, ob_dim + 0]) * _vob_scale_vx + _vob_off_vx
                _flight_vy_sum += float(vobs[0, ob_dim + 1]) * _vob_scale_vy + _vob_off_vy
                _flight_steps  += 1
                _peak_height = max(_peak_height, _height)
        # [/DEBUG: cmd-tracking]

        if phase != prev_phase:
            print(f"  → Phase {phase} ({PHASE_NAMES[phase]})")
            prev_phase = phase

        contact_str = f"  contacts: {contacts}" if contacts else ""
        state_str = (f"  h {_height:5.2f}m  vz {_vel_z:+5.2f}m/s  az {_accel_z:+6.2f}m/s²"
                     if _height is not None else "")
        # Push-phase-only penalty breakdown (exact per-step, coefficient-applied values, not a
        # phase mean) — basic_foot_slip/basic_joint_torqueSpeed/ph1_push_torque_imbalance_* only
        # fire meaningfully in a narrow window right at takeoff, so a phase-mean washes them out.
        push_penalty_str = ""
        if phase == 1:
            _r = reward_df.iloc[0]
            push_penalty_str = (
                f"  | torqueSpeed {_r.get('basic_joint_torqueSpeed', 0.0):+.4f}  "
                f"imbal_leg {_r.get('ph1_push_torque_imbalance_leg', 0.0):+.4f}  "
                f"imbal_type {_r.get('ph1_push_torque_imbalance_type', 0.0):+.4f}  "
                f"foot_slip {_r.get('basic_foot_slip', 0.0):+.4f}  "
                f"smoothness {_r.get('basic_smoothness', 0.0):+.4f}")
        print(f"    step {step:4d}  |  reward {reward[0]:+.4f}  "
              f"τ_max {max_torque:5.1f} Nm  ω_max {max_speed:5.1f} rad/s  "
              f"var_leg {_imb['var_leg']:7.2f}  var_type {_imb['var_type']:7.2f}{state_str}{contact_str}{push_penalty_str}")

        torque_csv_rows.append([
            step, f'{max_torque:.4f}', f'{max_speed:.4f}', f'{float(reward[0]):.6f}',
            f"{_imb['var_haa']:.6f}", f"{_imb['var_hfe']:.6f}", f"{_imb['var_kfe']:.6f}",
            f"{_imb['var_leg']:.6f}", f"{_imb['haa_mean']:.6f}", f"{_imb['hfe_mean']:.6f}",
            f"{_imb['kfe_mean']:.6f}", f"{_imb['var_type']:.6f}", contacts])

        slack = control_dt - step_time
        if slack > 0:
            time.sleep(slack)

        if done[0]:
            reason = env.get_jump_done_reason()
            reason_str = {1: "SUCCESS", 2: "FALL", 3: "TIMEOUT", 4: "FLIP",
                          5: "CROUCH_TOO_LOW", 6: "PUSH_TIMEOUT",
                          7: "FLIGHT_TOO_SHORT", 8: "LAND_TIMEOUT"}.get(reason, f"UNKNOWN({reason})")
            body_name = env.get_last_terminal_body_name()
            body_str  = f"  |  body: {body_name}" if body_name else ""
            print(f"  Terminal at step {step}  |  reason: {reason_str}{body_str}")
            already_reset = True  # VectorizedEnvironment::perAgentStep() already reset the env inside env.step()
            break
    else:
        print(f"  Timeout at step {n_steps - 1}")

    if ep_torques:
        _log_torque_speed(writer, ep_torques, ep_speeds, ep_phases_ts, episode)
        _log_torque_speed_combined(writer, ep_torques, ep_speeds, ep_phases_ts, episode)
        _log_torque_speed_vs_time(writer, ep_torques, ep_speeds, ep_phases_ts, episode)

    if ep_heights:
        _log_body_state(writer, ep_heights, ep_vels, ep_phases_ts, episode)
    elif not _vob_loaded:
        print("  [state] vob scaling not found — height/velocity/acceleration plot skipped")

    if torque_csv_rows:
        with open(episode_torque_csv, 'w', newline='') as _f:
            _w = csv.writer(_f)
            _w.writerow(_TORQUE_CSV_HEADER)
            _w.writerows(torque_csv_rows)
        print(f"  [torque] {len(torque_csv_rows)} steps saved → {episode_torque_csv}")

    if perjoint_csv_rows:  # [DEBUG 07-21]
        with open(perjoint_torque_csv, 'w', newline='') as _f:
            _w = csv.writer(_f)
            _w.writerow(_PERJOINT_CSV_HEADER)
            _w.writerows(perjoint_csv_rows)
        _n_over = sum(row[7] for row in perjoint_csv_rows)
        _n_near_urdf = sum(row[8] for row in perjoint_csv_rows)
        print(f"  [torque/perjoint] {len(perjoint_csv_rows)} rows saved → {perjoint_torque_csv}  "
              f"({_n_over} over-ceiling-while-same-sign, {_n_near_urdf} near URDF limit)")

    _print_summary(sums, counts, episode)
    _print_torque_imbalance(imbal_sums, counts, episode)

    # [DEBUG: cmd-tracking]
    if _vob_loaded:
        if _flight_steps > 0:
            mean_vx = _flight_vx_sum / _flight_steps
            mean_vy = _flight_vy_sum / _flight_steps
            print(f"  Command Tracking ({_flight_steps} flight steps):")
            print(f"    peak_height - h_cmd:  {_peak_height - h_cmd:+.3f} m"
                  f"   (peak={_peak_height:.3f}  cmd={h_cmd:.3f})")
            print(f"    mean_vx     - vx_cmd: {mean_vx - vx_cmd:+.3f} m/s"
                  f"   (mean={mean_vx:+.3f}  cmd={vx_cmd:+.3f})")
            print(f"    mean_vy     - vy_cmd: {mean_vy - vy_cmd:+.3f} m/s"
                  f"   (mean={mean_vy:+.3f}  cmd={vy_cmd:+.3f})")
        else:
            print("  Command Tracking: flight phase not reached.")
    # [/DEBUG: cmd-tracking]

    if quit_flag:
        break

    # ── inter-episode: set commands for next episode ──────────────────────────
    pending_h_cmd = pending_vx_cmd = pending_vy_cmd = None
    waiting_for_space = True
    if mode == 'ref_trajectory':
        sys.stdout.write(
            f"Next episode — current: h={h_cmd:.2f}m  vx={vx_cmd:+.2f}m/s  vy={vy_cmd:+.2f}m/s\n"
            f"  [ref_trajectory] SPACE saves {len(ref_traj_log)}-step CSV; h/x/y<val>+Enter to set cmd: ")
    elif mode == 'play':
        sys.stdout.write(
            f"Next episode — SPACE to replay again; h/x/y<val>+Enter to set cmd: ")
    else:
        sys.stdout.write(
            f"Next episode — current: h={h_cmd:.2f}m  vx={vx_cmd:+.2f}m/s  vy={vy_cmd:+.2f}m/s\n"
            f"  h/x/y<val>+Enter to set, Space after value to confirm+continue, SPACE=random: ")
    sys.stdout.flush()
    while waiting_for_space and not quit_flag:
        time.sleep(0.05)

    if mode == 'ref_trajectory' and ref_traj_log:
        with open(ref_traj_csv, 'w', newline='') as _f:
            _w = csv.writer(_f)
            _w.writerow(['step',
                         'a0','a1','a2','a3','a4','a5',
                         'a6','a7','a8','a9','a10','a11'])
            for i, jq in enumerate(ref_traj_log):
                _w.writerow([i] + [f'{v:.6f}' for v in jq])
        print(f"  [ref] {len(ref_traj_log)} steps saved → {ref_traj_csv}")

    has_override = pending_h_cmd is not None or pending_vx_cmd is not None or pending_vy_cmd is not None
    if has_override:
        new_h  = pending_h_cmd  if pending_h_cmd  is not None else h_cmd
        new_vx = pending_vx_cmd if pending_vx_cmd is not None else vx_cmd
        new_vy = pending_vy_cmd if pending_vy_cmd is not None else vy_cmd
        env.set_fixed_command(new_h, new_vx, new_vy)
        print(f"  [cmd override] h={new_h:.2f} m  vx={new_vx:+.2f} m/s  vy={new_vy:+.2f} m/s")

    # Skip the reset if the env already auto-reset itself (inside env.step(), when done[0] fired) and
    # no command override was given — calling reset() again would just discard that state and draw a
    # second, unrelated RSI/command sample, which is what was making the pose shown during this wait
    # unreliable. Still needed when: no auto-reset happened (manual 'r' reset, or the rare true-timeout
    # fallthrough), or a command override needs to be applied (the auto-reset's command draw predates it).
    if has_override or not already_reset:
        env.reset()

writer.close()
input("\n[debug] Close RaisimUnity first, then press Enter to shut down the server...")
env.turn_off_visualization()
print("Finished.")
