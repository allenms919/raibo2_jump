#!/usr/bin/env python3
"""
raibo2_pose.py — Interactive FK/IK visualizer for Raibo2 via RaisimUnity (port 8082)

Usage (works from either venv):
    python raisimGymTorch/env/envs/rsg_raibot/util/raibo2_pose.py

Commands (type 'help' at prompt for full list):
    nominal                       — nominal standing pose
    set LF HAA 15                 — set joint angle in degrees (LF/RF/LH/RH, HAA/HFE/KFE)
    set all HFE 80                — set one joint type across all legs
    fk LF                         — forward kinematics: print LF foot position in body frame
    fk all                        — FK for all four legs
    ik LF 0.34 0.20 -0.49         — IK: foot position in body frame → joint angles
    ik RF sym                     — copy RF angles from LF (mirror HAA sign)
    ik all sym                    — mirror LF→RF and LH→RH
    body 0 0 0.54                 — set body CoM position (x y z in world frame)
    rot 0 0 0                     — set body orientation (roll pitch yaw in degrees)
    show                          — print current gc and joint angles
    quit                          — exit
"""

import os
import sys
import cmd
import threading
import time

# Insert .venv site-packages BEFORE importing numpy so raisimpy gets the numpy
# it was compiled against (2.x), not the one bundled with .railab.
# LD_LIBRARY_PATH must also include raisimLib — use pose.sh to launch.
sys.path.insert(0, "/home/allen/allen/raisim/.venv/lib/python3.10/site-packages")
try:
    import raisimpy as raisim
except ImportError as e:
    sys.exit(f"Cannot import raisimpy: {e}\nRun via pose.sh, not directly.")

import numpy as np

LICENSE  = "/home/allen/.raisim/activation.raisim"
_REPO    = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../"))
URDF     = os.path.join(_REPO, "rsc/raibo2/urdf/raibo2.urdf")
PORT     = 8082

# ── Robot geometry (from URDF) ──────────────────────────────────────────────────
L1 = 0.32        # thigh length (HFE → KFE)
L2 = 0.30404     # shank + foot length (KFE → foot sphere centre)

# HAA joint origins in TORSO frame (from URDF joint xyz)
HAA_ORIGIN = {
    "LF": np.array([ 0.3474,  0.1015, 0.0435]),
    "RF": np.array([ 0.3474, -0.1015, 0.0435]),
    "LH": np.array([-0.3474,  0.1015, 0.0435]),
    "RH": np.array([-0.3474, -0.1015, 0.0435]),
}

# HFE lateral offset from HAA joint in HAA frame (positive = left)
D_LAT = {"LF":  0.09453, "RF": -0.09453, "LH":  0.09453, "RH": -0.09453}

# gc joint slice: gc[7:19] = 12 joints, ordered LF/RF/LH/RH, each HAA/HFE/KFE
JOINT_SLICE = {"LF": slice(7, 10), "RF": slice(10, 13),
               "LH": slice(13, 16), "RH": slice(16, 19)}
JOINT_NAMES = ["HAA", "HFE", "KFE"]

# Symmetry partners (HAA sign is flipped, HFE/KFE copied)
SYM_PAIR = {"LF": "RF", "LH": "RH", "RF": "LF", "RH": "LH"}

# User-defined joint limits in radians
LIMITS = {
    "HAA": (-np.radians(30), np.radians(30)),
    "HFE": ( np.radians(0),  np.radians(120)),
    "KFE": (-np.radians(120), -np.radians(40)),
}

# Nominal standing pose
GC_NOMINAL = np.array([
    0.0, 0.0, 0.54,          # position
    1.0, 0.0, 0.0, 0.0,      # quaternion w x y z
    0.0,  0.559836, -1.119672,   # LF
    0.0,  0.559836, -1.119672,   # RF
    0.0,  0.559836, -1.119672,   # LH
    0.0,  0.559836, -1.119672,   # RH
])


# ── Math helpers ─────────────────────────────────────────────────────────────────
def Rx(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

def euler_to_quat(roll, pitch, yaw):
    """Roll-pitch-yaw (rad) → quaternion [w, x, y, z]."""
    cr, sr = np.cos(roll/2), np.sin(roll/2)
    cp, sp = np.cos(pitch/2), np.sin(pitch/2)
    cy, sy = np.cos(yaw/2), np.sin(yaw/2)
    return np.array([
        cr*cp*cy + sr*sp*sy,
        sr*cp*cy - cr*sp*sy,
        cr*sp*cy + sr*cp*sy,
        cr*cp*sy - sr*sp*cy,
    ])


def fk_leg(leg: str, joints: np.ndarray) -> np.ndarray:
    """Forward kinematics: [HAA, HFE, KFE] → foot centre in TORSO frame."""
    haa, hfe, kfe = joints
    p_hfe = HAA_ORIGIN[leg] + Rx(haa) @ np.array([0.0, D_LAT[leg], 0.0])
    foot_in_haa = np.array([
        -L1*np.sin(hfe) - L2*np.sin(hfe + kfe),
        0.0,
        -L1*np.cos(hfe) - L2*np.cos(hfe + kfe),
    ])
    return p_hfe + Rx(haa) @ foot_in_haa


def ik_leg(leg: str, foot_body: np.ndarray) -> np.ndarray:
    """
    Inverse kinematics: foot centre in TORSO frame → [HAA, HFE, KFE].
    Raises ValueError if the target is unreachable.
    """
    p_rel = foot_body - HAA_ORIGIN[leg]
    px, py, pz = p_rel
    d = D_LAT[leg]

    # ── HAA ────────────────────────────────────────────────────────────────────
    ryz = np.sqrt(py**2 + pz**2)
    if ryz < abs(d):
        raise ValueError(
            f"Unreachable: lateral distance {ryz:.4f} < hip offset {abs(d):.4f}")
    haa = np.arctan2(pz, py) + np.arccos(np.clip(d / ryz, -1.0, 1.0))

    # ── foot in HAA frame ──────────────────────────────────────────────────────
    px_h = px
    pz_h = -py * np.sin(haa) + pz * np.cos(haa)
    r2 = px_h**2 + pz_h**2

    # ── KFE ────────────────────────────────────────────────────────────────────
    c_kfe = np.clip((r2 - L1**2 - L2**2) / (2 * L1 * L2), -1.0, 1.0)
    s_kfe = -np.sqrt(1.0 - c_kfe**2)   # negative → knee bends backward
    kfe = np.arctan2(s_kfe, c_kfe)

    # ── HFE ────────────────────────────────────────────────────────────────────
    M = L1 + L2 * c_kfe
    N = L2 * s_kfe
    sin_hfe = (N * pz_h - M * px_h) / r2
    cos_hfe = (-M * pz_h - N * px_h) / r2
    hfe = np.arctan2(sin_hfe, cos_hfe)

    return np.array([haa, hfe, kfe])


def check_limits(joints: np.ndarray, leg: str) -> list[str]:
    """Return list of limit-violation messages (empty if all OK)."""
    warnings = []
    for i, name in enumerate(JOINT_NAMES):
        lo, hi = LIMITS[name]
        if joints[i] < lo or joints[i] > hi:
            warnings.append(
                f"  {leg} {name} = {np.degrees(joints[i]):.1f}° "
                f"outside [{np.degrees(lo):.0f}°, {np.degrees(hi):.0f}°]")
    return warnings


# ── REPL ─────────────────────────────────────────────────────────────────────────
class PoseShell(cmd.Cmd):
    intro  = "\nRaibo2 pose tool  |  port 8082  |  type 'help' for commands\n"
    prompt = "pose> "

    def __init__(self, robot):
        super().__init__()
        self.robot = robot
        self.gc    = GC_NOMINAL.copy()
        self.gv    = np.zeros(18)   # 6 base + 12 joints
        self._push()

    # ── internal ────────────────────────────────────────────────────────────────
    def _push(self):
        self.robot.setGeneralizedCoordinate(self.gc)
        self.robot.setGeneralizedVelocity(self.gv)

    def _joints(self, leg: str) -> np.ndarray:
        return self.gc[JOINT_SLICE[leg]].copy()

    def _set_joints(self, leg: str, joints: np.ndarray):
        self.gc[JOINT_SLICE[leg]] = joints

    def _print_joints(self, leg: str):
        j = self._joints(leg)
        print(f"  {leg}: HAA={np.degrees(j[0]):+7.2f}°  "
              f"HFE={np.degrees(j[1]):+7.2f}°  KFE={np.degrees(j[2]):+7.2f}°")

    # ── commands ─────────────────────────────────────────────────────────────────
    def do_nominal(self, _):
        """nominal — reset to nominal standing pose."""
        self.gc = GC_NOMINAL.copy()
        self._push()
        print("Nominal pose set.")

    def do_show(self, _):
        """show — print current gc and joint angles."""
        pos = self.gc[0:3]
        quat = self.gc[3:7]
        print(f"  body pos : {pos}")
        print(f"  body quat: {quat}")
        for leg in ("LF", "RF", "LH", "RH"):
            self._print_joints(leg)

    def do_set(self, line):
        """set <leg|all> <joint|all> <degrees>
    leg  : LF RF LH RH all
    joint: HAA HFE KFE all
    e.g. : set LF HFE 60   |   set all KFE -80"""
        parts = line.split()
        if len(parts) != 3:
            print("Usage: set <leg|all> <joint|all> <degrees>"); return
        leg_arg, joint_arg, val_str = parts
        try:
            val = np.radians(float(val_str))
        except ValueError:
            print("Invalid angle."); return

        legs   = ["LF", "RF", "LH", "RH"] if leg_arg.lower() == "all" else [leg_arg.upper()]
        joints = JOINT_NAMES if joint_arg.lower() == "all" else [joint_arg.upper()]

        for l in legs:
            if l not in JOINT_SLICE:
                print(f"Unknown leg: {l}"); return
            j = self._joints(l)
            for jname in joints:
                if jname not in JOINT_NAMES:
                    print(f"Unknown joint: {jname}"); return
                idx = JOINT_NAMES.index(jname)
                j[idx] = val
            warns = check_limits(j, l)
            self._set_joints(l, j)
            for w in warns:
                print(f"WARN {w}")

        self._push()
        for l in legs:
            self._print_joints(l)

    def do_fk(self, line):
        """fk <leg|all> — print foot position in body frame."""
        leg_arg = line.strip().upper()
        legs = ["LF", "RF", "LH", "RH"] if leg_arg == "ALL" else [leg_arg]
        for l in legs:
            if l not in JOINT_SLICE:
                print(f"Unknown leg: {l}"); return
            p = fk_leg(l, self._joints(l))
            print(f"  {l} foot body frame: x={p[0]:+.4f}  y={p[1]:+.4f}  z={p[2]:+.4f}")

    def do_ik(self, line):
        """ik <leg|all> <x y z | sym>
    Foot position in body frame, or 'sym' to mirror from bilateral partner.
    e.g.: ik LF 0.34 0.196 -0.49
          ik RF sym   (copies LF with HAA sign-flipped)
          ik all sym  (mirrors LF→RF and LH→RH)"""
        parts = line.split()
        if not parts:
            print("Usage: ik <leg|all> <x y z | sym>"); return
        leg_arg = parts[0].upper()
        legs = ["LF", "RF", "LH", "RH"] if leg_arg == "ALL" else [leg_arg]

        # sym mode
        if len(parts) == 2 and parts[1].lower() == "sym":
            for l in legs:
                partner = SYM_PAIR[l]
                j_partner = self._joints(partner).copy()
                j_sym = j_partner.copy()
                j_sym[0] = -j_partner[0]   # negate HAA
                warns = check_limits(j_sym, l)
                self._set_joints(l, j_sym)
                for w in warns:
                    print(f"WARN {w}")
            self._push()
            for l in legs:
                self._print_joints(l)
            return

        # xyz mode
        if len(parts) != 4:
            print("Usage: ik <leg> <x y z>  or  ik <leg|all> sym"); return
        try:
            foot = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
        except ValueError:
            print("Invalid coordinates."); return

        for l in legs:
            if l not in JOINT_SLICE:
                print(f"Unknown leg: {l}"); return
            try:
                j = ik_leg(l, foot)
            except ValueError as e:
                print(f"  {l}: IK failed — {e}"); continue
            warns = check_limits(j, l)
            self._set_joints(l, j)
            for w in warns:
                print(f"WARN {w}")
            self._print_joints(l)
            p_check = fk_leg(l, j)
            err = np.linalg.norm(p_check - foot)
            if err > 1e-4:
                print(f"  {l}: FK residual {err*1000:.2f} mm")

        self._push()

    def do_body(self, line):
        """body <x y z> — set body position in world frame."""
        parts = line.split()
        if len(parts) != 3:
            print("Usage: body <x y z>"); return
        try:
            self.gc[0:3] = [float(p) for p in parts]
        except ValueError:
            print("Invalid values."); return
        self._push()
        print(f"  body pos: {self.gc[0:3]}")

    def do_rot(self, line):
        """rot <roll pitch yaw> — set body orientation in degrees (RPY)."""
        parts = line.split()
        if len(parts) != 3:
            print("Usage: rot <roll pitch yaw> (degrees)"); return
        try:
            rpy = [np.radians(float(p)) for p in parts]
        except ValueError:
            print("Invalid values."); return
        self.gc[3:7] = euler_to_quat(*rpy)
        self._push()
        print(f"  body quat (w x y z): {self.gc[3:7]}")

    def do_quit(self, _):
        """quit — exit."""
        return True

    def do_exit(self, _):
        """exit — exit."""
        return True

    def default(self, line):
        print(f"Unknown command: {line!r}  (type 'help' for commands)")

    def emptyline(self):
        pass


# ── Main ─────────────────────────────────────────────────────────────────────────
def main():
    raisim.World.setLicenseFile(LICENSE)
    world = raisim.World()
    world.setTimeStep(0.01)
    world.addGround()

    robot = world.addArticulatedSystem(URDF)
    robot.setName("raibo2")
    robot.setGeneralizedCoordinate(GC_NOMINAL)
    robot.setGeneralizedVelocity(np.zeros(robot.getDOF()))

    server = raisim.RaisimServer(world)
    server.launchServer(PORT)
    print(f"RaisimUnity server started on port {PORT}")

    shell = PoseShell(robot)
    stop  = threading.Event()

    def render_loop():
        while not stop.is_set():
            # Re-apply gc every frame so physics can't move the robot
            robot.setGeneralizedCoordinate(shell.gc)
            robot.setGeneralizedVelocity(shell.gv)
            server.integrateWorldThreadSafe()
            time.sleep(0.02)   # 50 Hz

    t = threading.Thread(target=render_loop, daemon=True)
    t.start()

    try:
        shell.cmdloop()
    finally:
        stop.set()
        t.join(timeout=1.0)
        server.killServer()
        print("Server stopped.")


if __name__ == "__main__":
    main()
