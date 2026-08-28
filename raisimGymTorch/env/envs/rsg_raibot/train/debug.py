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
    p<val>+Enter  — force RSI start phase: 0=stand,1=push,2=flight,3=land,-1=random (persistent
                    until changed again — e.g. type p3 then Enter to always start Land-init episodes)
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
input_field       = None    # 'h', 'x', 'y', or 'p' while accumulating a value
input_buffer      = []      # chars accumulated for the active field
pending_h_cmd     = None    # float or None
pending_vx_cmd    = None
pending_vy_cmd    = None
pending_phase     = None    # int (0-3) or None; forced RSI start phase override — see set_forced_start_phase()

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
        global pending_h_cmd, pending_vx_cmd, pending_vy_cmd, pending_phase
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
                        elif ch in ('p', 'P'):
                            input_field = 'p'
                            input_buffer.clear()
                            sys.stdout.write('\n  phase (0=stand,1=push,2=flight,3=land,-1=random) : ')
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
                                elif input_field == 'p':
                                    phase_val = int(val)
                                    if phase_val not in (-1, 0, 1, 2, 3):
                                        raise ValueError(f"phase must be -1..3, got {phase_val}")
                                    pending_phase = phase_val
                                    sys.stdout.write(
                                        f'\n  phase → {phase_val} '
                                        f'({"random" if phase_val < 0 else PHASE_NAMES[phase_val]})\n')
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

# Motor hardware torque-speed curve (MOR — motor operating range). Switched 2026-08-11 to the
# physics-based new MOR (robot/Raibo_MOR.hpp's reachableTorqueBounds() — real measured PMSM +
# 20S6P battery pack parameters), replacing the old flat-80Nm/taper-to-30rad/s approximation
# (robot/robotParameter.hpp's motor::getUpperTorqueBoundAtSpeed(), no longer used anywhere in the
# live training pipeline either — see trainManager.hpp/raibotController.hpp, 2026-08-10). Unlike
# the old curve, the new boundary depends on supply voltage, which is genuinely random per episode
# (EMF sampled in reset_env(), 72-83V range) — so this is no longer a fixed module-level curve;
# _draw_mor_lines() takes this episode's actual EMF (env.get_motor_emf(), read once at episode
# start in the main loop) and computes the boundary fresh each episode. Uses the episode's fixed
# EMF (unloaded/best-case ceiling), not the instantaneous load-sagged terminal voltage, as the
# single reference curve for a whole episode's scatter plot — see getMotorEmf()'s own comment.
#
# These values (through _MOR_FLUX below) are fallback defaults only -- overridden from this
# checkpoint's own weight_cfg['environment']['motor'] once that loads, further down this file
# (2026-08-20 fix; see the comment there for why they were hardcoded here in the first place).
_MOR_REDUCTION_RATIO      = 7.15
_MOR_PHASE_RESISTANCE     = 0.068
_MOR_PHASE_INDUCTANCE     = 3.338e-4
_MOR_POLE_PAIRS           = 15.0
_MOR_TORQUE_CONSTANT      = 0.311     # Nm/A, rotor
_MOR_RATED_CURRENT        = 11.95     # A
_MOR_DRIVER_CURRENT_LIMIT = 40.0      # A
_MOR_SAT_C0, _MOR_SAT_C1, _MOR_SAT_C2 = -0.237, 0.323, -0.00166
_MOR_SQRT3 = np.sqrt(3.0)
_MOR_FLUX  = _MOR_TORQUE_CONSTANT / (1.5 * _MOR_POLE_PAIRS)
_MOTOR_PLOT_SPEED_RANGE = 45.0  # rad/s — domain to draw the MOR lines over


def _mor_current_to_torque(i):
    """Rotor current (A) -> rotor torque (Nm). Same piecewise curve as Raibo_MOR.hpp's
    currentToTorque(): linear below rated_current, quadratic saturation fit above it."""
    i = np.asarray(i, dtype=np.float64)
    sign = np.where(i < 0.0, -1.0, 1.0)
    magnitude = np.minimum(np.abs(i), _MOR_DRIVER_CURRENT_LIMIT)
    linear = magnitude * _MOR_TORQUE_CONSTANT
    saturated = _MOR_SAT_C0 + _MOR_SAT_C1 * magnitude + _MOR_SAT_C2 * magnitude ** 2
    torque = np.where(magnitude <= _MOR_RATED_CURRENT, linear, saturated)
    return sign * torque


def _mor_reachable_joint_torque_bounds(joint_speed, supply_voltage):
    """New MOR (Raibo_MOR.hpp's reachableTorqueBounds()), joint-referenced. joint_speed: array of
    signed joint speeds (rad/s); supply_voltage: this episode's EMF (V, scalar — see module
    comment). Returns (lowerTorque, upperTorque) arrays, joint-frame Nm — does NOT intersect with
    URDF limits (a no-op in this project anyway, given how generously urdf_actuation_limit is set)."""
    joint_speed = np.asarray(joint_speed, dtype=np.float64)
    rotor_velocity = joint_speed * _MOR_REDUCTION_RATIO
    we = _MOR_POLE_PAIRS * rotor_velocity
    impedance_sq = _MOR_PHASE_RESISTANCE ** 2 + (we * _MOR_PHASE_INDUCTANCE) ** 2
    cross_term = 2.0 * _MOR_PHASE_RESISTANCE * _MOR_FLUX * we
    back_emf_sq = (_MOR_FLUX * we) ** 2

    max_phase_v = max(0.0, supply_voltage) / _MOR_SQRT3
    offset = back_emf_sq - max_phase_v ** 2

    safe = impedance_sq > 1e-12
    disc = cross_term ** 2 - 4.0 * impedance_sq * np.where(safe, offset, 0.0)
    two_imp = 2.0 * np.where(safe, impedance_sq, 1.0)
    has_root = safe & (disc >= 0.0)
    root = np.sqrt(np.maximum(disc, 0.0))
    lower_i = np.where(has_root, (-cross_term - root) / two_imp, -cross_term / two_imp)
    upper_i = np.where(has_root, (-cross_term + root) / two_imp, -cross_term / two_imp)
    lower_i = np.where(safe, lower_i, -_MOR_DRIVER_CURRENT_LIMIT)
    upper_i = np.where(safe, upper_i, _MOR_DRIVER_CURRENT_LIMIT)
    lower_i = np.clip(lower_i, -_MOR_DRIVER_CURRENT_LIMIT, _MOR_DRIVER_CURRENT_LIMIT)
    upper_i = np.clip(upper_i, -_MOR_DRIVER_CURRENT_LIMIT, _MOR_DRIVER_CURRENT_LIMIT)

    upper_t = _mor_current_to_torque(upper_i)
    lower_t = _mor_current_to_torque(lower_i)
    linear_peak = _MOR_TORQUE_CONSTANT * _MOR_RATED_CURRENT
    upper_t = np.where((upper_i > _MOR_RATED_CURRENT) & (lower_i < _MOR_RATED_CURRENT),
                        np.maximum(upper_t, linear_peak), upper_t)
    lower_t = np.where((lower_i < -_MOR_RATED_CURRENT) & (upper_i > -_MOR_RATED_CURRENT),
                        np.minimum(lower_t, -linear_peak), lower_t)

    return lower_t * _MOR_REDUCTION_RATIO, upper_t * _MOR_REDUCTION_RATIO


def _motor_ceiling(speed_abs):
    """Old flat-80/taper-20->30 curve, robot/robotParameter.hpp's getSaturatedTorqueAtMotorSpeed()
    — kept as-is (driving-quadrant-only convenience form for the per-joint CSV's ceiling column),
    unrelated to the torque-speed graphs' red MOR lines, which now use the new MOR above."""
    _knee, _max_speed, _torque_max = 20.0, 30.0, 80.0
    if speed_abs <= _knee:
        return _torque_max
    if speed_abs < _max_speed:
        return _torque_max * (_max_speed - speed_abs) / (_max_speed - _knee)
    return 0.0


def _draw_mor_lines(ax, supply_voltage, **kwargs):
    """Draws the new-MOR torque boundary (upper + lower, voltage+current-limited operating region)
    across the full signed joint-speed domain, at this episode's actual EMF."""
    style = dict(color='red', linewidth=0.8, linestyle='--', alpha=0.5)
    style.update(kwargs)
    s = np.linspace(-_MOTOR_PLOT_SPEED_RANGE, _MOTOR_PLOT_SPEED_RANGE, 400)
    lower, upper = _mor_reachable_joint_torque_bounds(s, supply_voltage)
    ax.plot(s, upper, **style)
    style_no_label = dict(style)
    style_no_label.pop('label', None)  # avoid duplicate legend entry for the lower curve
    ax.plot(s, lower, **style_no_label)

# ── battery power model (2026-08-10) ──────────────────────────────────────────
# Post-hoc, debug.py-only computation of battery pack current demand from the already-logged
# per-substep joint torque/speed — NOT wired into training or action clipping anywhere (those still
# use the old flat-80Nm/taper motor::getSaturatedTorqueAtMotorSpeed() curve above; this is purely a
# visualization of what the *new*, physically-measured PMSM+battery model — see
# ~/Downloads/Raibo2 MOR_20260806/Raibo_MOR.hpp — would say the pack is drawing). Formulas mirror
# that file's currentToTorque()/updatePower() exactly: rotor current from rotor torque (linear below
# rated_current, quadratic saturation-fit inverse above it), copper loss per motor
# (1.5*phaseResistance*current^2), mechanical power (jointTorque*jointVelocity, joint frame ==
# rotor frame for a lossless gearbox), summed over 12 motors to get total demand, then
# R*I^2 - emf*I + demand = 0 solved for the battery pack current I.
#
# Parameters below are RAIBO2's real measured motor + 20S6P battery pack values, copied from that
# reference codebase's cfg.yaml `motor:` block (same numbers behind the ~71.7 Nm figure discussed
# 2026-08-06 — driver_current_limit=40A -> ~10.03 Nm rotor -> 71.69 Nm at the joint).
#
# Fallback defaults only, same as the _MOR_* block above -- overridden from this checkpoint's own
# weight_cfg['environment']['motor'] once that loads, further down this file (2026-08-20 fix).
_REDUCTION_RATIO       = 7.15        # jointTorque / rotorTorque
_PHASE_RESISTANCE      = 0.068       # Ohm, per phase, measured
_ROTOR_TORQUE_CONSTANT = 0.311       # Nm/A (rotor), measured, exact below rated_current
_RATED_CURRENT         = 11.95       # A, where the linear torque-current region ends
_DRIVER_CURRENT_LIMIT  = 40.0        # A, hard ceiling the driver enforces
_SATURATION_C0         = -0.237      # fitted tau = c0 + c1*i + c2*i^2, rotor torque/current, above rated_current
_SATURATION_C1         = 0.323
_SATURATION_C2         = -0.00166

# EMF is this episode's actual sampled battery voltage (env.get_motor_emf(), see reset_env()'s
# per-episode EMF randomization) — passed into _compute_battery_current()/_log_battery_current()
# per call, not a fixed constant (was hardcoded to 72.0V here until 2026-08-11; that no longer
# matches training, which resamples EMF every episode). Each substep is still solved independently
# against that single per-episode EMF, not the reference model's real step-to-step terminal-voltage
# feedback (power_.terminalVoltage carried from the previous step, sagging under load) — a
# simplification kept from the original design, just no longer pinned to one fixed voltage.
_BATTERY_RESISTANCE = 0.200 + 0.0016  # Ohm — pack cells (0.200) + main fuse (0.0016)

# Pack current limits (2026-08-10, user-supplied) — Raibo_MOR.hpp's PowerSource.currentMax/currentMin,
# discharge (positive, motoring) / charge (negative, regenerative braking feeding back into the pack).
# Fallback defaults -- overridden from weight_cfg['environment']['motor']['battery_current_max'/'_min']
# once that loads, further down this file (2026-08-20 fix).
_BATTERY_CURRENT_MAX = 45.0   # A, discharge limit
_BATTERY_CURRENT_MIN = -10.0  # A, charge (regen) limit

# Pack voltage bounds (2026-08-11) — cfg.yaml's motor.battery_voltage_max/min. _VOLTAGE_MAX (83V,
# "fully charged") is a real fixed physical ceiling (~4.15V/cell on this 20S pack) — used here to
# clip the terminal-voltage plot, mirroring the overvoltage protection a real pack/BMS would apply
# during regen charging (see debug discussion), which Raibo_MOR.hpp itself does not model at all.
# _VOLTAGE_CUTOFF (60V) is the real hardware discharge cutoff (~3.0V/cell) that this project's own
# battery_voltage_min (72V, "nominal") deliberately stays above — drawn as a reference line only,
# NOT used as a clip bound, since nothing in the live pipeline enforces it either.
# _BATTERY_VOLTAGE_MAX is a fallback default -- overridden from
# weight_cfg['environment']['motor']['battery_voltage_max'] once that loads, further down this file
# (2026-08-20 fix). _BATTERY_VOLTAGE_CUTOFF has no cfg.yaml equivalent and is never overridden.
_BATTERY_VOLTAGE_MAX    = 83.0  # V, fully charged — real physical ceiling, clips the plotted curve
_BATTERY_VOLTAGE_CUTOFF = 60.0  # V, true hardware discharge cutoff — reference line only, not enforced


def _torque_to_current(rotor_torque):
    """Rotor torque (Nm, any-shape ndarray) -> rotor current (A). Inverts Raibo_MOR.hpp's
    currentToTorque(): exact linear relation below rated_current, quadratic saturation-fit inverse
    (quadratic formula, '+' root, matching the reference C++ exactly) above it, clamped to
    driver_current_limit."""
    rotor_torque = np.asarray(rotor_torque, dtype=np.float64)
    sign = np.where(rotor_torque < 0.0, -1.0, 1.0)
    magnitude = np.abs(rotor_torque)
    rated_torque = _ROTOR_TORQUE_CONSTANT * _RATED_CURRENT

    linear_current = magnitude / _ROTOR_TORQUE_CONSTANT
    if abs(_SATURATION_C2) > 1e-12:
        discriminant = _SATURATION_C1 ** 2 - 4.0 * _SATURATION_C2 * (_SATURATION_C0 - magnitude)
        sat_current = np.where(
            discriminant >= 0.0,
            (-_SATURATION_C1 + np.sqrt(np.maximum(discriminant, 0.0))) / (2.0 * _SATURATION_C2),
            linear_current)  # torque no current can produce (per reference comment) -> fall back
    elif abs(_SATURATION_C1) > 1e-12:
        sat_current = (magnitude - _SATURATION_C0) / _SATURATION_C1
    else:
        sat_current = linear_current

    current = np.where(magnitude <= rated_torque, linear_current, sat_current)
    current = np.minimum(current, _DRIVER_CURRENT_LIMIT)
    return sign * current


def _compute_battery_current(torques, speeds, emf):
    """torques/speeds: (T,12) joint-frame Nm / rad/s, signed, one row per substep (same data the
    torque-speed scatter plots use). emf: this episode's actual sampled battery voltage (V, see
    env.get_motor_emf()). Returns (T,) battery pack current (A) demanded at each substep. See this
    section's header comment for the formula."""
    torques = np.asarray(torques, dtype=np.float64)
    speeds  = np.asarray(speeds, dtype=np.float64)

    rotor_torque = torques / _REDUCTION_RATIO
    delivered_current = _torque_to_current(rotor_torque)                          # (T,12) A
    electrical = 1.5 * _PHASE_RESISTANCE * np.sum(delivered_current ** 2, axis=1)  # (T,) W, copper loss
    mechanical = np.sum(torques * speeds, axis=1)                                 # (T,) W
    demand = mechanical + electrical                                              # (T,) W

    r = _BATTERY_RESISTANCE
    discriminant = emf * emf - 4.0 * r * demand
    current = np.where(
        discriminant >= 0.0,
        (emf - np.sqrt(np.maximum(discriminant, 0.0))) / (2.0 * r),
        emf / (2.0 * r))  # past what this episode's emf can supply: no real root, clamp to the vertex
    return current


def _compute_terminal_voltage(current, emf):
    """current: (T,) battery pack current (A, from _compute_battery_current()); negative = charging
    (regen). emf: this episode's sampled battery voltage (V). Returns (T,) terminal voltage under
    load: emf - current*resistance, clipped to [0, _BATTERY_VOLTAGE_MAX] — NOT clipped at emf itself
    (unlike Raibo_MOR.hpp's MotorModel::updatePower(), which clamps to [0, emf]). During charging
    (current < 0), -current*resistance is positive, so terminal voltage genuinely rises above emf
    (standard internal-resistance battery behavior) up to the pack's real fixed physical ceiling
    (_BATTERY_VOLTAGE_MAX, 83V/"fully charged") — the real overvoltage limit a BMS/brake-resistor
    would protect against, not the episode's own EMF (see debug discussion)."""
    return np.clip(emf - current * _BATTERY_RESISTANCE, 0.0, _BATTERY_VOLTAGE_MAX)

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
              f"var_kfe={s['var_kfe']/n:7.2f}  var_type={s['var_type']/n:7.2f}   "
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
parser.add_argument('--speed',        required=False, default=1.0, type=float,
                    help='playback speed multiplier for the real-time pacing sleep, e.g. 0.25 '
                         '= quarter speed / 4x slower (does not affect physics, only visualization '
                         'pacing — substeps are not individually visible to this script, only whole '
                         'control steps, so this scales the per-control-step sleep instead)')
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

control_dt    = weight_cfg['environment']['control_dt']
simulation_dt = weight_cfg['environment']['simulation_dt']  # nominal substep dt — see _log_battery_current()
n_steps       = math.floor(weight_cfg['environment']['max_time'] / control_dt)

# ── MOR/battery constants: read from this checkpoint's own cfg.yaml (2026-08-20) ──────────────
# Was hardcoded at module level (see _MOR_*/_ROTOR_TORQUE_CONSTANT etc. above) purely because those
# constants are consumed by module-level functions defined before weight_cfg exists — not a real
# design constraint, just never revisited once weight_cfg-based loading was wired up for other
# fields. That let this script's MOR curve/battery-current estimate silently drift out of sync with
# whatever a given checkpoint actually trained with (exactly the real-hardware-vs-newMOR mismatch
# found 2026-08-20 comparing debug.py's constants against raidrive_app.yaml). Overriding the module
# globals here, right after weight_cfg loads, means every checkpoint's own recorded motor: block is
# always the source of truth, whatever it happens to be — the hardcoded values above only matter as
# fallback defaults if this script is ever imported without going through this loading path.
_motor_cfg = weight_cfg['environment']['motor']
_MOR_REDUCTION_RATIO      = _motor_cfg['reduction_ratio']
_MOR_PHASE_RESISTANCE     = _motor_cfg['phase_resistance']
_MOR_PHASE_INDUCTANCE     = _motor_cfg['phase_inductance']
_MOR_POLE_PAIRS           = _motor_cfg['pole_pairs']
_MOR_TORQUE_CONSTANT      = _motor_cfg['torque_constant']
_MOR_RATED_CURRENT        = _motor_cfg['rated_current']
_MOR_DRIVER_CURRENT_LIMIT = _motor_cfg['driver_current_limit']
_MOR_SAT_C0 = _motor_cfg['saturation_c0']
_MOR_SAT_C1 = _motor_cfg['saturation_c1']
_MOR_SAT_C2 = _motor_cfg['saturation_c2']
_MOR_FLUX   = _MOR_TORQUE_CONSTANT / (1.5 * _MOR_POLE_PAIRS)  # derived -- must be recomputed after the override above

_REDUCTION_RATIO       = _MOR_REDUCTION_RATIO
_PHASE_RESISTANCE      = _MOR_PHASE_RESISTANCE
_ROTOR_TORQUE_CONSTANT = _MOR_TORQUE_CONSTANT
_RATED_CURRENT         = _MOR_RATED_CURRENT
_DRIVER_CURRENT_LIMIT  = _MOR_DRIVER_CURRENT_LIMIT
_SATURATION_C0 = _MOR_SAT_C0
_SATURATION_C1 = _MOR_SAT_C1
_SATURATION_C2 = _MOR_SAT_C2
_BATTERY_RESISTANCE = _motor_cfg['battery_resistance_cells'] + _motor_cfg['battery_resistance_fuse']
_BATTERY_CURRENT_MAX = _motor_cfg['battery_current_max']
_BATTERY_CURRENT_MIN = _motor_cfg['battery_current_min']
_BATTERY_VOLTAGE_MAX = _motor_cfg['battery_voltage_max']
# _BATTERY_VOLTAGE_CUTOFF (60V, real hardware discharge cutoff) has no cfg.yaml equivalent -- stays
# the hardcoded reference-line-only value defined above, nothing to override here.

# ── environment ───────────────────────────────────────────────────────────────
env     = VecEnv(RaisimGymEnv(home_path + "/rsc", dump(weight_cfg['environment'], Dumper=RoundTripDumper)))
ob_dim  = env.num_obs
act_dim = env.num_acts

env.load_scaling(os.path.join(weight_dir, "scale"), iteration_number, tester=True)

# ── per-episode torque/imbalance CSV: one file per debug.py run (timestamped at startup),
# overwritten after every episode — see main loop ─────────────────────────────
episode_torque_csv = os.path.join(weight_dir, f'episode_torque_{time.strftime("%Y%m%d_%H%M%S")}.csv')
_TORQUE_CSV_HEADER = ['step', 'max_torque_Nm', 'max_speed_rad_s', 'reward',
                      'var_haa', 'var_hfe', 'var_kfe',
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
def _log_torque_speed(writer, ep_torques, ep_speeds, ep_phases, episode, supply_voltage):
    torques = np.array(ep_torques)  # (T, 12)
    speeds  = np.array(ep_speeds)   # (T, 12)
    phases  = np.array(ep_phases)   # (T,)

    fig, axes = plt.subplots(4, 3, figsize=(12, 14))
    fig.suptitle(f'Episode {episode} — Torque-Speed per Joint  (MOR @ emf={supply_voltage:.1f}V)', fontsize=11)

    for j in range(12):
        row, col = j // 3, j % 3
        ax = axes[row, col]
        for p, color in enumerate(_PHASE_COLORS):
            mask = phases == p
            if mask.any():
                ax.scatter(speeds[mask, j], torques[mask, j],
                           c=color, s=5, alpha=0.6, label=PHASE_NAMES[p])
        _draw_mor_lines(ax, supply_voltage)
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
    writer.add_figure('debug/torque_speed_per_joint', fig, global_step=episode)
    writer.flush()
    plt.close(fig)

# All 12 joints overlaid on one shared axes (phase-colored, motor-limit overlay) — same data as
# _log_torque_speed's per-joint grid, but as a single combined scatter so the whole robot's
# torque-speed envelope (and any hardware-limit violations, from any joint) is visible at a glance
# instead of needing to scan 12 subplots. Complements tester.py's combined plot, which only has the
# per-step max-over-joints (loses the other 11 joints' points); this uses the full per-joint data.
def _log_torque_speed_combined(writer, ep_torques, ep_speeds, ep_phases, episode, supply_voltage):
    torques = np.array(ep_torques)  # (T, 12)
    speeds  = np.array(ep_speeds)   # (T, 12)
    phases  = np.array(ep_phases)   # (T,)
    phases_rep = np.repeat(phases, 12)  # (T*12,) — one phase label per (speed,torque) point

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.suptitle(f'Episode {episode} — Torque-Speed, All Joints  (MOR @ emf={supply_voltage:.1f}V)', fontsize=11)

    for p, color in enumerate(_PHASE_COLORS):
        mask = phases_rep == p
        if mask.any():
            ax.scatter(speeds.flatten()[mask], torques.flatten()[mask],
                       c=color, s=4, alpha=0.4, label=PHASE_NAMES[p])
    _draw_mor_lines(ax, supply_voltage, label='motor limit (MOR)')
    ax.axhline(0, color='gray', linewidth=0.5, alpha=0.5)
    ax.axvline(0, color='gray', linewidth=0.5, alpha=0.5)
    ax.set_xlabel('Speed (rad/s)')
    ax.set_ylabel('Torque (Nm)')
    ax.legend(fontsize=8, markerscale=2)

    plt.tight_layout()
    writer.add_figure('debug/torque_speed_all_joints', fig, global_step=episode)
    writer.flush()
    plt.close(fig)

def _phase_spans(phases, t, dt=control_dt):
    """Contiguous phase segments (t_start, t_end, phase_idx) for axvspan background shading —
    same convention as _log_body_state. dt is the spacing of `t` (control_dt for control-step-
    resolution series, simulation_dt for substep-resolution ones — see _log_battery_current())."""
    spans = []
    start = 0
    for i in range(1, len(phases) + 1):
        if i == len(phases) or phases[i] != phases[start]:
            spans.append((t[start], t[i - 1] + dt, phases[start]))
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

# Per-joint acceleration-vs-time, same 4x3 grid convention as _log_torque_speed_vs_time above.
# No separate acceleration source exists (control-step resolution) — derived by finite-differencing
# ep_speeds (control_dt apart), same signed vel_j_signed data the speed-vs-time plot already uses.
# np.diff(..., prepend=speeds[:1]) keeps the row count at T (first row reads 0 rather than being
# dropped), so it lines up with the same t = arange(T)*control_dt axis as the other vs-time plots.
def _log_accel_vs_time(writer, ep_speeds, ep_phases, episode):
    speeds = np.array(ep_speeds)  # (T, 12)
    phases = np.array(ep_phases)  # (T,)
    accels = np.diff(speeds, axis=0, prepend=speeds[:1]) / control_dt  # (T, 12), rad/s^2
    t = np.arange(len(phases)) * control_dt
    spans = _phase_spans(phases, t)
    phase_handles = [Patch(facecolor=_PHASE_COLORS[p], alpha=0.15, label=PHASE_NAMES[p])
                     for p in range(N_PHASES)]

    fig, axes = plt.subplots(4, 3, figsize=(12, 14))
    fig.suptitle(f'Episode {episode} — Acceleration vs Time per Joint', fontsize=11)
    for j in range(12):
        row, col = j // 3, j % 3
        ax = axes[row, col]
        for t0, t1, p in spans:
            ax.axvspan(t0, t1, color=_PHASE_COLORS[p], alpha=0.15, linewidth=0)
        ax.plot(t, accels[:, j], color='black', linewidth=1.0)
        ax.set_title(JOINT_NAMES[j], fontsize=9)
        ax.set_xlabel('Time (s)', fontsize=7)
        ax.set_ylabel('Accel (rad/s^2)', fontsize=7)
        ax.tick_params(labelsize=6)
    fig.legend(handles=phase_handles, loc='upper right', fontsize=8)
    plt.tight_layout()
    writer.add_figure('debug/accel_time_per_joint', fig, global_step=episode)
    plt.close(fig)
    writer.flush()

# Single-line mean(|acceleration|) across all 12 joints vs. time — same absolute-value-then-mean
# reduction as basic_joint_speed/basic_joint_torque's own mean|.| convention, so this reads on a
# comparable scale to those. Reuses the same finite-differenced accels as _log_accel_vs_time above;
# taking abs() before the mean means sign cancellation across joints can't hide real accel activity.
def _log_mean_abs_accel_vs_time(writer, ep_speeds, ep_phases, episode):
    speeds = np.array(ep_speeds)  # (T, 12)
    phases = np.array(ep_phases)  # (T,)
    accels = np.diff(speeds, axis=0, prepend=speeds[:1]) / control_dt  # (T, 12), rad/s^2
    mean_abs_accel = np.abs(accels).mean(axis=1)  # (T,)
    t = np.arange(len(phases)) * control_dt
    spans = _phase_spans(phases, t)
    phase_handles = [Patch(facecolor=_PHASE_COLORS[p], alpha=0.15, label=PHASE_NAMES[p])
                     for p in range(N_PHASES)]

    fig, ax = plt.subplots(figsize=(10, 3))
    for t0, t1, p in spans:
        ax.axvspan(t0, t1, color=_PHASE_COLORS[p], alpha=0.15, linewidth=0)
    ax.plot(t, mean_abs_accel, color='black', linewidth=1.2)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Mean |accel| over 12 joints (rad/s^2)')
    ax.set_title(f'Episode {episode} — Mean |Acceleration| vs Time')
    ax.legend(handles=phase_handles, loc='upper right', fontsize=7)
    plt.tight_layout()
    writer.add_figure('debug/mean_abs_accel_time', fig, global_step=episode)
    plt.close(fig)
    writer.flush()

# ── battery current vs time ────────────────────────────────────────────────────
def _log_battery_current(writer, ep_substep_torques, ep_substep_speeds, ep_substep_phases, episode, emf):
    """Battery pack current (A) vs. time, at substep resolution (same source data as the
    torque-speed scatter plots — see _compute_battery_current()'s header comment for the model).
    emf: this episode's actual sampled battery voltage (V, see env.get_motor_emf()). Same
    single-axes, phase-shaded style as _log_body_state()."""
    torques = np.array(ep_substep_torques)
    speeds  = np.array(ep_substep_speeds)
    phases  = np.array(ep_substep_phases)
    current = _compute_battery_current(torques, speeds, emf)

    t = np.arange(len(current)) * simulation_dt
    spans = _phase_spans(phases, t, dt=simulation_dt)
    phase_handles = [Patch(facecolor=_PHASE_COLORS[p], alpha=0.15, label=PHASE_NAMES[p])
                     for p in range(N_PHASES)]

    fig, ax = plt.subplots(figsize=(10, 3))
    for t0, t1, p in spans:
        ax.axvspan(t0, t1, color=_PHASE_COLORS[p], alpha=0.15, linewidth=0)
    ax.plot(t, current, color='black', linewidth=1.0)
    ax.axhline(_BATTERY_CURRENT_MAX, color='red', linewidth=0.8, linestyle='--', alpha=0.6,
               label=f'discharge limit ({_BATTERY_CURRENT_MAX:.0f}A)')
    ax.axhline(_BATTERY_CURRENT_MIN, color='red', linewidth=0.8, linestyle='--', alpha=0.6,
               label=f'charge limit ({_BATTERY_CURRENT_MIN:.0f}A)')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Battery current (A)')
    ax.set_title(f'Episode {episode} — Battery Pack Current (emf={emf:.2f}V)')
    limit_handles, limit_labels = ax.get_legend_handles_labels()
    ax.legend(handles=phase_handles + limit_handles, loc='upper right', fontsize=7)
    plt.tight_layout()
    writer.add_figure('debug/battery_current', fig, global_step=episode)
    writer.flush()
    plt.close(fig)


# ── terminal voltage vs time ────────────────────────────────────────────────────
def _log_terminal_voltage(writer, ep_substep_torques, ep_substep_speeds, ep_substep_phases, episode, emf):
    """Battery terminal voltage (V) vs. time, at substep resolution — emf - current*resistance,
    clipped to [0, _BATTERY_VOLTAGE_MAX] (see _compute_terminal_voltage()), NOT capped at emf, so
    charging/regen current (current < 0, e.g. during landing braking) correctly shows voltage rising
    above emf rather than being clipped back down to it. emf: this episode's actual sampled battery
    voltage, drawn as a blue reference line so the sag/rise is visible relative to the episode's own
    starting point. Two red reference lines mark the pack's real physical bounds: _BATTERY_VOLTAGE_CUTOFF
    (60V, the true hardware discharge-cutoff floor — unused anywhere in the live pipeline, this
    project's own battery_voltage_min of 72V stays above it, context only) and _BATTERY_VOLTAGE_MAX
    (83V, the overcharge ceiling — this one IS the plot's actual clip bound, see
    _compute_terminal_voltage()). Same single-axes, phase-shaded style as _log_battery_current()."""
    torques = np.array(ep_substep_torques)
    speeds  = np.array(ep_substep_speeds)
    phases  = np.array(ep_substep_phases)
    current = _compute_battery_current(torques, speeds, emf)
    voltage = _compute_terminal_voltage(current, emf)

    t = np.arange(len(voltage)) * simulation_dt
    spans = _phase_spans(phases, t, dt=simulation_dt)
    phase_handles = [Patch(facecolor=_PHASE_COLORS[p], alpha=0.15, label=PHASE_NAMES[p])
                     for p in range(N_PHASES)]

    fig, ax = plt.subplots(figsize=(10, 3))
    for t0, t1, p in spans:
        ax.axvspan(t0, t1, color=_PHASE_COLORS[p], alpha=0.15, linewidth=0)
    ax.plot(t, voltage, color='black', linewidth=1.0)
    ax.axhline(emf, color='blue', linewidth=0.8, linestyle='--', alpha=0.6,
               label=f'episode emf ({emf:.2f}V)')
    ax.axhline(_BATTERY_VOLTAGE_CUTOFF, color='red', linewidth=0.8, linestyle='--', alpha=0.6,
               label=f'discharge cutoff floor ({_BATTERY_VOLTAGE_CUTOFF:.0f}V, unused)')
    ax.axhline(_BATTERY_VOLTAGE_MAX, color='red', linewidth=0.8, linestyle='--', alpha=0.6,
               label=f'overcharge ceiling ({_BATTERY_VOLTAGE_MAX:.0f}V, plot clip)')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Terminal voltage (V)')
    ax.set_title(f'Episode {episode} — Battery Terminal Voltage (emf={emf:.2f}V)')
    limit_handles, limit_labels = ax.get_legend_handles_labels()
    ax.legend(handles=phase_handles + limit_handles, loc='upper right', fontsize=7)
    plt.tight_layout()
    writer.add_figure('debug/battery_terminal_voltage', fig, global_step=episode)
    writer.flush()
    plt.close(fig)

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
print("Between episodes: h/x/y/p<val>+Enter to set, Space to confirm+continue, SPACE=random")
print("  p<val>: force RSI start phase (0=stand,1=push,2=flight,3=land,-1=random), persistent until changed")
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
    # Per-SUBSTEP (2026-08-06), feeding only the torque-speed scatter plots (_log_torque_speed/
    # _log_torque_speed_combined) — every physics substep within each control step, not just the
    # last one ep_torques/ep_speeds above capture. See get_substep_per_joint_stats_signed()'s
    # docstring. ep_torques/ep_speeds/ep_phases_ts stay control-step-resolution, unchanged, since
    # _log_torque_speed_vs_time's time axis assumes one point per control_dt.
    ep_substep_torques = []  # (12,) arrays, one per substep
    ep_substep_speeds  = []
    ep_substep_phases  = []  # phase index, repeated once per substep in that control step

    # Read initial obs and reverse-normalize to get raw command values
    init_obs = env.observe(False)
    init_obs = init_obs[0] if isinstance(init_obs, tuple) else init_obs
    def _unnorm(idx):
        return float(init_obs[0, idx]) * float(np.sqrt(env.var[idx] + 1e-8)) + float(env.mean[idx])
    h_cmd  = _unnorm(0)
    vx_cmd = _unnorm(1)
    vy_cmd = _unnorm(2)
    # Captured once here, at episode start, rather than at episode end where the env may have
    # already auto-reset into the NEXT episode's (newly re-sampled) EMF — see get_motor_emf()'s
    # own comment. Fixed for the whole episode either way, so this is exact, not an approximation.
    episode_emf = env.get_motor_emf()

    print(f"{'─'*40}")
    print(f"Episode {episode}  |  cmd: h={h_cmd:.2f}m  vx={vx_cmd:+.2f}m/s  vy={vy_cmd:+.2f}m/s  |  emf={episode_emf:.2f}V")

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
        # If this step ended the episode, VectorizedEnvironment::perAgentStep() already auto-reset
        # the env inside env.step() above — the live getters below would return the freshly
        # RSI-sampled NEXT episode's phase/joint-stats/contacts, not this (terminal) step's. Use the
        # last* snapshots (taken in reset_env() before the overwrite) instead in that case.
        if done[0]:
            phase = env.get_last_jump_phase()
            max_torque, max_speed = env.get_last_joint_stats()
            tau_j, vel_j = env.get_last_per_joint_stats()
            tau_j_signed, vel_j_signed = env.get_last_per_joint_stats_signed()
            joint_angles = env.get_last_joint_angles()
            contacts = env.get_last_contact_debug_info()
            substep_tau, substep_vel = env.get_last_substep_per_joint_stats_signed()
        else:
            phase = env.get_jump_phase()
            max_torque, max_speed = env.get_joint_stats()
            tau_j, vel_j = env.get_per_joint_stats()
            joint_angles = env.get_joint_angles()
            contacts = env.get_contact_debug_info()

            # [DEBUG 07-21] per-joint signed torque/speed. A "last" signed getter (07-30) now exists
            # too — see the done[0] branch above — so this is available on terminal steps as well.
            tau_j_signed, vel_j_signed = env.get_per_joint_stats_signed()
            substep_tau, substep_vel = env.get_substep_per_joint_stats_signed()
            for _j in range(12):
                _t, _v = float(tau_j_signed[_j]), float(vel_j_signed[_j])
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
        writer.add_scalar("debug/torque_imbalance_var_type", _imb['var_type'], global_step)
        writer.flush()
        global_step += 1
        # Signed (07-30), not abs — feeds the torque-speed plots below, which now show all four
        # quadrants (driving vs. braking) instead of collapsing everything into quadrant I.
        ep_torques.append(np.asarray(tau_j_signed, dtype=np.float32).copy())
        ep_speeds.append(np.asarray(vel_j_signed, dtype=np.float32).copy())
        # Substep-resolution (2026-08-06) — one (12,) row per physics substep in this control step,
        # not just the last one above. substep_tau/substep_vel are (numSubsteps, 12).
        ep_substep_torques.extend(substep_tau)
        ep_substep_speeds.extend(substep_vel)
        ep_substep_phases.extend([phase] * len(substep_tau))
        ep_phases_ts.append(phase)
        # ─────────────────────────────────────────────────────────────────────

        # Direct body-state readout (07-30 fix): reads gc_/gv_ straight from the environment's cached
        # state instead of re-observing. The previous approach called env.observe() a second time per
        # step to get post-step h/vz — but observe() isn't a pure read (buildActorObs() draws from the
        # shared RNG gen_ via randomizeState(), the same generator domain randomization draws from),
        # so that extra call was silently desyncing the RNG stream and changing the actual randomized
        # physics of the run being watched. get_body_state()/get_last_body_state() have no such side
        # effects, and get_last_body_state() (snapshotted before auto-reset, same pattern as
        # get_last_per_joint_stats() etc.) means this now also works correctly on the terminal step,
        # unlike the old vobs-based version which had to skip it.
        if done[0]:
            _height, _vx, _vy, _vel_z = env.get_last_body_state()
        else:
            _height, _vx, _vy, _vel_z = env.get_body_state()
        _accel_z = (_vel_z - ep_vels[-1]) / control_dt if ep_vels else 0.0
        ep_heights.append(_height)
        ep_vels.append(_vel_z)
        if phase == 2:
            _flight_vx_sum += _vx
            _flight_vy_sum += _vy
            _flight_steps  += 1
            _peak_height = max(_peak_height, _height)

        if phase != prev_phase:
            print(f"  → Phase {phase} ({PHASE_NAMES[phase]})")
            prev_phase = phase

        contact_str = f"  contacts: {contacts}" if contacts else ""
        state_str = f"  h {_height:5.2f}m  vz {_vel_z:+5.2f}m/s  az {_accel_z:+6.2f}m/s²"
        # Push/Flight-phase reward breakdown (exact per-step, coefficient-applied values, not a phase
        # mean) — basic_foot_slip/basic_MOR only fire meaningfully in a narrow window right
        # at takeoff, so a phase-mean washes them out. Every nonzero-coefficient term active in that
        # phase — ph1_push_*/ph2_flight_* (phase-specific) first, then every basic_*/cmd_* term
        # (active every phase in jump mode, not just this one) in cfg.yaml reward-block order.
        # Stand/Land (phase 0/3) previously printed nothing here at all — basic_battery_limit added
        # for those too (2026-08-19, user request), kept minimal (just this one term, not the full
        # Push/Flight-style breakdown) since that's specifically what was asked for.
        phase_reward_str = ""
        if phase == 1:
            _r = reward_df.iloc[0]
            _vz_required = env.get_vz_required()  # exact gating threshold this step's reward used
            phase_reward_str = (
                f"  | vzReq {_vz_required:5.2f}  "
                f"vert_vel {_r.get('ph1_push_vert_vel_aligned', 0.0):+.4f}  "
                f"vert_accel {_r.get('ph1_push_vert_accel_aligned', 0.0):+.4f}  "
                f"crouch {_r.get('ph1_push_crouch', 0.0):+.4f}  "
                f"imbal_type {_r.get('ph1_push_torque_imbalance_type', 0.0):+.4f}  "
                f"cmd_angular {_r.get('cmd_angular', 0.0):+.4f}  "
                f"torque {_r.get('basic_joint_torque', 0.0):+.4f}  "
                f"speed {_r.get('basic_joint_speed', 0.0):+.4f}  "
                f"accel {_r.get('basic_joint_accel', 0.0):+.4f}  "
                f"MOR {_r.get('basic_MOR', 0.0):+.4f}  "
                f"battery_limit {_r.get('basic_battery_limit', 0.0):+.4f}  "
                f"smoothness {_r.get('basic_smoothness', 0.0):+.4f}  "
                f"haa_pos {_r.get('basic_haa_pos', 0.0):+.4f}  "
                f"hfe_pos {_r.get('basic_hfe_pos', 0.0):+.4f}  "
                f"kfe_pos {_r.get('basic_kfe_pos', 0.0):+.4f}  "
                f"orientation {_r.get('basic_orientation', 0.0):+.4f}  "
                f"roll_pitch {_r.get('basic_roll_pitch', 0.0):+.4f}  "
                f"drift {_r.get('basic_drift', 0.0):+.4f}  "
                f"foot_slip {_r.get('basic_foot_slip', 0.0):+.4f}  "
                f"symmetry {_r.get('basic_joint_symmetry', 0.0):+.4f}")
            # Raw HFE/KFE joint angles, not rewards — [LF,RF,LH,RH] order, degrees. Added to trace
            # basic_hfe_pos/basic_kfe_pos penalty spikes right before takeoff back to the actual pose.
            _hfe_deg = np.degrees(joint_angles[[1, 4, 7, 10]])
            _kfe_deg = np.degrees(joint_angles[[2, 5, 8, 11]])
            phase_reward_str += (
                f"  | hfe[LF,RF,LH,RH] {_hfe_deg[0]:+6.1f}/{_hfe_deg[1]:+6.1f}/"
                f"{_hfe_deg[2]:+6.1f}/{_hfe_deg[3]:+6.1f} deg  "
                f"kfe[LF,RF,LH,RH] {_kfe_deg[0]:+6.1f}/{_kfe_deg[1]:+6.1f}/"
                f"{_kfe_deg[2]:+6.1f}/{_kfe_deg[3]:+6.1f} deg")
        elif phase == 2:
            _r = reward_df.iloc[0]
            phase_reward_str = (
                f"  | flight_vel {_r.get('ph2_flight_vel', 0.0):+.4f}  "
                f"cmd_angular {_r.get('cmd_angular', 0.0):+.4f}  "
                f"torque {_r.get('basic_joint_torque', 0.0):+.4f}  "
                f"speed {_r.get('basic_joint_speed', 0.0):+.4f}  "
                f"MOR {_r.get('basic_MOR', 0.0):+.4f}  "
                f"battery_limit {_r.get('basic_battery_limit', 0.0):+.4f}  "
                f"smoothness {_r.get('basic_smoothness', 0.0):+.4f}  "
                f"haa_pos {_r.get('basic_haa_pos', 0.0):+.4f}  "
                f"hfe_pos {_r.get('basic_hfe_pos', 0.0):+.4f}  "
                f"kfe_pos {_r.get('basic_kfe_pos', 0.0):+.4f}  "
                f"orientation {_r.get('basic_orientation', 0.0):+.4f}  "
                f"roll_pitch {_r.get('basic_roll_pitch', 0.0):+.4f}  "
                f"drift {_r.get('basic_drift', 0.0):+.4f}  "
                f"foot_slip {_r.get('basic_foot_slip', 0.0):+.4f}  "
                f"symmetry {_r.get('basic_joint_symmetry', 0.0):+.4f}")
        elif phase in (0, 3):
            _r = reward_df.iloc[0]
            phase_reward_str = f"  | battery_limit {_r.get('basic_battery_limit', 0.0):+.4f}"
        print(f"    step {step:4d}  |  reward {reward[0]:+.4f}  "
              f"τ_max {max_torque:5.1f} Nm  ω_max {max_speed:5.1f} rad/s  "
              f"var_type {_imb['var_type']:7.2f}{state_str}{contact_str}{phase_reward_str}")

        torque_csv_rows.append([
            step, f'{max_torque:.4f}', f'{max_speed:.4f}', f'{float(reward[0]):.6f}',
            f"{_imb['var_haa']:.6f}", f"{_imb['var_hfe']:.6f}", f"{_imb['var_kfe']:.6f}",
            f"{_imb['haa_mean']:.6f}", f"{_imb['hfe_mean']:.6f}",
            f"{_imb['kfe_mean']:.6f}", f"{_imb['var_type']:.6f}", contacts])

        slack = control_dt / args.speed - step_time
        if slack > 0:
            time.sleep(slack)

        if done[0]:
            reason = env.get_jump_done_reason()
            reason_str = {1: "SUCCESS", 2: "FALL", 3: "TIMEOUT", 4: "FLIP",
                          5: "CROUCH_TOO_LOW", 6: "PUSH_TIMEOUT",
                          7: "FLIGHT_TOO_SHORT",
                          8: "NOT_STABLE_IN_TOGGLE"}.get(reason, f"UNKNOWN({reason})")
            body_name = env.get_last_terminal_body_name()
            body_str  = f"  |  body: {body_name}" if body_name else ""
            print(f"  Terminal at step {step}  |  reason: {reason_str}{body_str}")
            already_reset = True  # VectorizedEnvironment::perAgentStep() already reset the env inside env.step()
            break
    else:
        print(f"  Timeout at step {n_steps - 1}")

    if ep_torques:
        # Substep-resolution (2026-08-06) for the scatter plots — see ep_substep_torques' own
        # comment for why these differ from ep_torques/ep_speeds (control-step-resolution, still
        # used below for the vs-time plot, which needs a regular control_dt-spaced x-axis).
        _log_torque_speed(writer, ep_substep_torques, ep_substep_speeds, ep_substep_phases, episode, episode_emf)
        _log_torque_speed_combined(writer, ep_substep_torques, ep_substep_speeds, ep_substep_phases, episode, episode_emf)
        _log_torque_speed_vs_time(writer, ep_torques, ep_speeds, ep_phases_ts, episode)
        _log_accel_vs_time(writer, ep_speeds, ep_phases_ts, episode)
        _log_mean_abs_accel_vs_time(writer, ep_speeds, ep_phases_ts, episode)
        _log_battery_current(writer, ep_substep_torques, ep_substep_speeds, ep_substep_phases, episode, episode_emf)
        _log_terminal_voltage(writer, ep_substep_torques, ep_substep_speeds, ep_substep_phases, episode, episode_emf)

    if ep_heights:
        _log_body_state(writer, ep_heights, ep_vels, ep_phases_ts, episode)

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
    pending_h_cmd = pending_vx_cmd = pending_vy_cmd = pending_phase = None
    waiting_for_space = True
    if mode == 'ref_trajectory':
        sys.stdout.write(
            f"Next episode — current: h={h_cmd:.2f}m  vx={vx_cmd:+.2f}m/s  vy={vy_cmd:+.2f}m/s\n"
            f"  [ref_trajectory] SPACE saves {len(ref_traj_log)}-step CSV; h/x/y/p<val>+Enter to set: ")
    elif mode == 'play':
        sys.stdout.write(
            f"Next episode — SPACE to replay again; h/x/y/p<val>+Enter to set: ")
    else:
        sys.stdout.write(
            f"Next episode — current: h={h_cmd:.2f}m  vx={vx_cmd:+.2f}m/s  vy={vy_cmd:+.2f}m/s\n"
            f"  h/x/y/p<val>+Enter to set, Space after value to confirm+continue, SPACE=random: ")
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

    has_override = (pending_h_cmd is not None or pending_vx_cmd is not None
                    or pending_vy_cmd is not None or pending_phase is not None)
    if pending_phase is not None:
        env.set_forced_start_phase(pending_phase)
        phase_str = "random (RSI curriculum)" if pending_phase < 0 else PHASE_NAMES[pending_phase]
        print(f"  [phase override] forced RSI start phase = {pending_phase} ({phase_str})")
    if pending_h_cmd is not None or pending_vx_cmd is not None or pending_vy_cmd is not None:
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
