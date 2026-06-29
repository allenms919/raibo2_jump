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

from ruamel.yaml import YAML, dump, RoundTripDumper
from raisimGymTorch.env.RaisimGymVecEnv import RaisimGymVecEnv as VecEnv
from raisimGymTorch.env.bin.rsg_raibot import RaisimGymEnv
from raisimGymTorch.env.envs.rsg_raibot.train.model import RecurrentActorNetwork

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
PHASE_NAMES         = ['Prep', 'Push', 'Flight', 'Land']
N_PHASES            = 4
_PHASE_ACTIVE_TERMS = ['ph0_active', 'ph1_active', 'ph2_active', 'ph3_active']

def _phase_from_rewards(reward_df):
    row = reward_df.iloc[0]
    for p, term in enumerate(_PHASE_ACTIVE_TERMS):
        if abs(row.get(term, 0.0)) > 1e-9:
            return p
    return 0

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
_vob_scale_vx = _vob_off_vx = _vob_scale_vy = _vob_off_vy = _vob_scale_h = _vob_off_h = 0.0
_vob_mean_path = os.path.join(weight_dir, "scale", f"vob_mean{iteration_number}.csv")
_vob_var_path  = os.path.join(weight_dir, "scale", f"vob_var{iteration_number}.csv")
if os.path.exists(_vob_mean_path) and os.path.exists(_vob_var_path):
    _v_mean = np.loadtxt(_vob_mean_path, dtype=np.float32)
    _v_var  = np.loadtxt(_vob_var_path,  dtype=np.float32)
    env.wrapper.setValueObStatistics(_v_mean, _v_var, float(1e5))
    # privileged obs: body_lin_vel body frame [50:53], body_height [53], foot_grf body frame [54:66]
    _vob_scale_vx = float(np.sqrt(_v_var[50] + 1e-8));  _vob_off_vx = float(_v_mean[50])
    _vob_scale_vy = float(np.sqrt(_v_var[51] + 1e-8));  _vob_off_vy = float(_v_mean[51])
    _vob_scale_h  = float(np.sqrt(_v_var[53] + 1e-8));  _vob_off_h  = float(_v_mean[53])
    _vob_loaded = True
else:
    print("[warn] vob scaling not found — command tracking disabled")
# [/DEBUG: cmd-tracking]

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
    sums, counts = _new_accumulators()

    # [DEBUG: cmd-tracking]
    _flight_vx_sum = 0.0;  _flight_vy_sum = 0.0;  _flight_steps = 0;  _peak_height = 0.0
    # [/DEBUG: cmd-tracking]

    ref_traj_log = []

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
        obs = obs_raw[0] if isinstance(obs_raw, tuple) else obs_raw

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
        phase = _phase_from_rewards(reward_df)
        _accumulate(phase, reward_df, sums, counts)

        # ── TensorBoard: joint stats + phase ─────────────────────────────────
        max_torque, max_speed = env.get_joint_stats()
        writer.add_scalar("debug/max_joint_torque_Nm",   max_torque, global_step)
        writer.add_scalar("debug/max_joint_speed_rad_s", max_speed,  global_step)
        writer.add_scalar("debug/phase",                 phase,      global_step)
        writer.flush()
        global_step += 1
        # ─────────────────────────────────────────────────────────────────────

        # [DEBUG: cmd-tracking]
        # privileged obs: body_lin_vel body frame vx[50], vy[51], height[53]
        if _vob_loaded and phase == 2:
            _flight_vx_sum += float(obs[0, 50]) * _vob_scale_vx + _vob_off_vx
            _flight_vy_sum += float(obs[0, 51]) * _vob_scale_vy + _vob_off_vy
            _flight_steps  += 1
            _peak_height = max(_peak_height, float(obs[0, 53]) * _vob_scale_h + _vob_off_h)
        # [/DEBUG: cmd-tracking]

        if phase != prev_phase:
            print(f"  → Phase {phase} ({PHASE_NAMES[phase]})")
            prev_phase = phase

        contacts = env.get_contact_debug_info()
        contact_str = f"  contacts: {contacts}" if contacts else ""
        print(f"    step {step:4d}  |  reward {reward[0]:+.4f}  "
              f"τ_max {max_torque:5.1f} Nm  ω_max {max_speed:5.1f} rad/s{contact_str}")

        slack = control_dt - step_time
        if slack > 0:
            time.sleep(slack)

        if done[0]:
            reason = env.get_jump_done_reason()
            reason_str = {1: "SUCCESS", 2: "FALL", 3: "TIMEOUT", 4: "FLIP"}.get(reason, f"UNKNOWN({reason})")
            body_name = env.get_last_terminal_body_name()
            body_str  = f"  |  body: {body_name}" if body_name else ""
            print(f"  Terminal at step {step}  |  reason: {reason_str}{body_str}")
            break
    else:
        print(f"  Timeout at step {n_steps - 1}")

    _print_summary(sums, counts, episode)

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

    if pending_h_cmd is not None or pending_vx_cmd is not None or pending_vy_cmd is not None:
        new_h  = pending_h_cmd  if pending_h_cmd  is not None else h_cmd
        new_vx = pending_vx_cmd if pending_vx_cmd is not None else vx_cmd
        new_vy = pending_vy_cmd if pending_vy_cmd is not None else vy_cmd
        env.set_fixed_command(new_h, new_vx, new_vy)
        print(f"  [cmd override] h={new_h:.2f} m  vx={new_vx:+.2f} m/s  vy={new_vy:+.2f} m/s")

    env.reset()

writer.close()
input("\n[debug] Close RaisimUnity first, then press Enter to shut down the server...")
env.turn_off_visualization()
print("Finished.")
