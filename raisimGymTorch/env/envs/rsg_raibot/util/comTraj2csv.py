#!/usr/bin/env python3
"""
traj2csv.py — sample the reference trajectory from made_traj_1.py at 100 Hz
and write a CSV that matches the training episode length.

Usage:
    python traj2csv.py                          # writes ref_traj_made1.csv
    python traj2csv.py --out my_traj.csv
    python traj2csv.py --max_time 6.0 --dt 0.01

Output CSV columns:
    step    integer control-step index (0 … max_time/dt)
    time    time in seconds
    body_h  body CoM height in metres

The trajectory function in made_traj_1.py is defined up to t6 ≈ 2.35 s and
returns 0 beyond that.  This script clamps the tail to 0.54 m (nominal
standing height) so the full 6-second episode is covered.
"""

import argparse
import os
import sys
import csv
import numpy as np

# ── import com_height from the same util/ directory ───────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from made_traj_1 import com_height

# ── recompute t6 (trajectory end time) from the same constants ────────────────
_g      = 9.81
_omega  = np.pi / 0.3
_omega2 = 1.084 / 0.24
_t1 = 0.3
_t2 = _t1 + (np.pi / 2.0) / _omega2
_t3 = _t2 + 2.0 * 1.084 / _g
_t4 = _t3 + (np.pi - 1.27335) / _omega
_t5 = _t4 + 0.3
_t6 = _t5 + 1.0   # trajectory hold ends here; 0 returned by com_height beyond this

STAND_HEIGHT = 0.54   # hold value after trajectory ends

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(
    description="Sample made_traj_1.py at 100 Hz and write a reference CSV")
parser.add_argument('--out',      default='comTraj.csv',
                    help='output filename (default: comTraj.csv)')
parser.add_argument('--max_time', type=float, default=6.0,
                    help='episode max_time in seconds (default 6.0)')
parser.add_argument('--dt',       type=float, default=0.01,
                    help='control_dt in seconds (default 0.01 = 100 Hz)')
args = parser.parse_args()

# ── sample ────────────────────────────────────────────────────────────────────
n_steps = int(round(args.max_time / args.dt))   # 600 at default settings
times   = np.arange(n_steps + 1) * args.dt      # 0.00, 0.01, ..., 6.00  (601 values)

body_h           = com_height(times)
body_h[times > _t6] = STAND_HEIGHT              # clamp tail — com_height returns 0 here

# ── write ─────────────────────────────────────────────────────────────────────
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out)
with open(out_path, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['step', 'time', 'body_h'])
    for i, (t, h) in enumerate(zip(times, body_h)):
        w.writerow([i, f'{t:.4f}', f'{h:.6f}'])

print(f"Trajectory end (t6):  {_t6:.4f} s  →  holds at {STAND_HEIGHT} m")
print(f"Steps written:        {len(times)}  (step 0 … {n_steps}, "
      f"{args.max_time:.1f} s at {1/args.dt:.0f} Hz)")
print(f"Output:               {out_path}")
