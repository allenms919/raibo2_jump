# CLAUDE.md — Raibo2 Jump Training Repo

## Preamble

This repo is the workspace of an undergraduate researcher at RAILab (KAIST, Prof. Jemin Hwangbo) developing **in-place vertical jumping** for the **Raibo2 quadruped robot**. The framework is RaiSim-based physics simulation with a PPO reinforcement learning loop written in PyTorch. The approach is **reward shaping only** — no trajectory tracking, no motion imitation, no reference motion. The current sub-goal is to reliably discover and stabilize a full jump cycle (crouch → push → flight → landing) with acceptable jump height and a clean landing, before extending to directional jumps with command conditioning.

---

## Read These First

Before making any changes in a new session, read:

1. `claude/summary.md` — chronological log of all sessions, decisions, and open issues
2. `claude/prompts/reward_structure.md` — exact formulas for curriculum factor updates and reward coefficient interpolation

---

## Repo Architecture

| File | Role |
|---|---|
| `raisimGymTorch/env/envs/rsg_raibot/train/runner.py` | Main PPO training loop. Constructs actor (RecurrentActorNetwork + GRU), critic (MLP), PPO, and runs 5000 update iterations. Logs to wandb. Saves checkpoint + all key source files every `eval_every_n` updates. |
| `raisimGymTorch/env/envs/rsg_raibot/Environment.hpp` | RaisimGymEnv subclass. Thin glue: constructs world, robot, terrain, controller, manager. `step()` runs the inner sim loop. `updateInputs()` propagates jump phase from manager → controller. |
| `raisimGymTorch/env/envs/rsg_raibot/raibotController.hpp` | Robot interface: builds observation vector (49-dim), scales and applies actions as PD targets, manages GRU history input, exposes jump phase setter. |
| `raisimGymTorch/env/envs/rsg_raibot/trainManager.hpp` | Core training logic (~1200 lines). 4-phase jump FSM (`updateJumpPhase`), all reward computation (`updateReward`, `updateJumpReward`), domain randomization, curriculum update, terminal detection. |
| `raisimGymTorch/env/envs/rsg_raibot/cfg.yaml` | All hyperparameters: num_envs, dt, flags, curriculum schedules, and reward coefficients with `start >> end` curriculum syntax. |
| `raisimGymTorch/env/envs/rsg_raibot/train/model.py` | Network definitions: `RecurrentActorNetwork` (GRU encoder + MLP mapper), `RecurrentRolloutStorageActorOnly`, `evaluate()` for test mode. |
| `raisimGymTorch/env/envs/rsg_raibot/train/debug.py` | Single-env visualizer and per-phase reward debugger. Loads saved checkpoint cfg, advances curriculum to match iteration, prints per-phase mean reward breakdown. Uses `phX_active` reward indicators for phase detection. |

---

## Build Command

After any `.hpp` file change, recompile with:

```bash
source ~/venvs/.railab/bin/activate
cd /home/allen/allen/raisim/raisim-gym-raibo2-main
cmake . -DPYTHON_EXECUTABLE=$(which python) -DCMAKE_BUILD_TYPE=Release \
        -Draisim_DIR=/home/allen/allen/raisim/raisim_install/lib/cmake/raisim
make -j$(nproc)
```

Do **not** use `setup.py develop` — cmake cannot find the raisim package config that way.

---

## Observation and Action Space

### Actor Observation (66-dim)

| Range | Content | GRU/MLP |
|-------|---------|---------|
| `[0:4]` | Command (max_height, vx, vy, yaw_rate) — body frame | MLP only |
| `[4:8]` | Jump phase one-hot: [ph0, ph1, ph2, ph3] | MLP only |
| `[8:11]` | Body orientation: world z-axis in body frame (row 2 of rot matrix) | GRU |
| `[11:14]` | Body angular velocity (body frame) | GRU |
| `[14:26]` | Joint angles (12 joints: 4 legs × HAA/HFE/KFE) | GRU |
| `[26:38]` | Joint velocities | GRU |
| `[38:50]` | Previous action (last PD target sent) | GRU |
| `[50:53]` | Body linear velocity (body frame) | GRU |
| `[53]` | Body height above ground | GRU |
| `[54:66]` | Foot GRF, 3D × 4 feet (body frame) | GRU |

**GRU** sees `obs[8:66]` (58-dim: proprioception + body extras + GRF). **MLP mapper** sees GRU output + full 66-dim observation. Commands `[0:4]` and phase one-hot `[4:8]` go directly to MLP only.

### Critic Additional Observations (asymmetric)

Critic receives the actor observation plus 12 + asymObsDim extra features: body linear velocity, air/stance times per foot, body height above ground, and 4 × 24 = 96 height scan values from foot neighborhoods.

### Action Space

- **12-dim** joint position targets (one per joint)
- **Scaling:** `pTarget = action × actionStd + actionMean`
  - `actionMean` = nominal standing pose (`gc_init_.tail(12)`)
  - `actionStd` = 0.5 rad (constant for all joints)
- Executed via PD control: Kp = 100, Kd = 0.5 for all joints

`actionStd = 0.5` is mandatory for jump: deep crouch (body at ~20 cm) requires HFE ~114°, only reachable at ~2.5σ with 0.5. Reducing to 0.1 makes deep crouch kinematically unreachable.

---

## Reward Structure Summary

The reward kernel is a **plain sum** of all active terms: `total = Σ (raw_value × coefficient)`. Every reward term is recorded each step — phase-inactive terms are explicitly set to 0. Curriculum linearly interpolates each coefficient from its `start` value toward its `end` value as the curriculum factor grows from its initial value toward 1.0. For full formulas see `claude/prompts/reward_structure.md`.

---

## Curriculum System

Each curriculum entry in `cfg.yaml` has format `[start_iter, initial_factor, pow]`. Each PPO update after `start_iter`, the factor updates as `factor = factor ^ pow`. Because `factor ∈ (0,1)` and `pow ∈ (0,1)`, this is monotonically increasing toward 1.0. Reward coefficient is then `coeff = factor × (end − start) + start`, which interpolates from `start` toward `end`.

A `start >> end` reward coefficient starts exactly at `start` on initialization. After the first curriculum update, it jumps to `initial_factor × (end − start) + start` — it never re-passes through `start`. `push: [0, 0.1, 0.9820]` reaches ~99% by iter 300. `stand: [0, 0.1, 0.9732]` reaches ~99% by iter 200. `near_zero_start: [0, 0.001, 0.993]` keeps smoothness penalties near-zero until ~iter 200.

---

## FSM Overview

The jump FSM is **forward-only** (enforced by `enterPhase()` with `RSFATAL_IF(nextPhase <= jumpPhase_)`).

| Phase | Name | Transition Condition | Active Reward Terms |
|-------|------|---------------------|---------------------|
| 0 | Stand | all 4 feet contact ≥ 0.1 s AND phase timer ≥ 0.5 s → Ph1 | `ph0_stand_orientation`, `ph0_stand_foot_contact`, `ph0_stand_nominal_pose`; all `basic_*` |
| 1 | Push | ≤1 foot contact for 0.02 s → Ph2 | `ph1_push_vert_vel_low`, `ph1_push_vert_vel_high`, `ph1_push_orientation`, `ph1_push_pitch_vel`, `ph1_push_roll_vel`; all `basic_*` |
| 2 | Flight | any foot re-contacts for 0.02 s → Ph3 | `ph2_flight_increment`, `ph2_flight_orientation`, `ph2_flight_ascend`, `ph2_flight_descend`; all `basic_*` |
| 3 | Land | all 4 feet stable for 1.0 s → success terminal (+5.0) | `ph3_land_orientation`, `ph3_land_foot_contact`, `ph3_land_nominal_pose`; all `basic_*` |

Non-foot body contact at any phase → fall terminal (−10.0).

Phase presence indicators `ph0_active`–`ph3_active` (coeff `1e-4`) record 1.0 in the active phase each step — used by `debug.py` for phase detection and visible in wandb as phase duration per episode.

---

## Key Constraints (Do Not Violate)

- **Do not add trajectory tracking, motion imitation, or precomputed reference motion** — the entire approach is reward shaping only.
- **Do not restructure the FSM** without explicit instruction. The forward-only invariant is critical; regression paths were the source of multiple past exploits.
- **Do not modify `runner.py` or `model.py`** unless explicitly asked.
- **Every new reward term must appear in both `trainManager.hpp` and `cfg.yaml`** — a term recorded in C++ without a cfg entry will crash at reward initialization; a cfg entry without a record call will be allocated but always zero.
- **After any `.hpp` change, recompile before running training.** Forgetting this means the old binary runs with the new cfg — produces silent, confusing mismatches.
- **Do not reduce `actionStd` below 0.5** — deep crouch requires it (see Observation/Action section).
- **The `ph1_push_vert_vel_low` start coefficient must be ≥ 150** (with `correction` curriculum) or the jump pattern is not discovered. With the `push` curriculum (faster convergence), 150 is still the reference; 1000 can also work but has not been fully validated with the new push curriculum wiring.
- **Do not equalize terminal penalties across phases differently from the current flat −10** — asymmetric terminal rewards were the source of a major training exploit (bug documented 0405).
- **`cmd_angular` (1.5 >> 1.5) must remain active in jump mode** — it provides a nonzero `positiveSum` in all phases, which is required for the multiplicative reward kernel to pass gradients for negative terms. Without it, negative-only phases have zero gradient.

---

## Naming Conventions

Reward term names follow the pattern: `ph{N}_{phase_name}_{description}` for phase-specific terms, and `basic_{description}` for universal regularizers.

Examples: `ph0_stand_orientation`, `ph1_push_vert_vel_low`, `ph2_flight_increment`, `ph3_land_foot_contact`, `basic_joint_torque`, `basic_smoothness`.

New reward terms must be added in **two places simultaneously**:
1. `trainManager.hpp` — `rewards_->record("name", raw_value)` in both the active-phase block and the else-branch (recording 0.f when inactive)
2. `cfg.yaml` under `environment.reward:` — either a fixed scalar or `start >> end` for curriculum

If the term uses curriculum, also add `rewards_->applyCurriculum("name", curriculum_factor)` in `trainManager::curriculumUpdate()`.

---

## Workflow

- **This Claude chat session** (claude.ai) = research discussion, reward design, debugging analysis, planning. Code changes are discussed and written here as prompts/diffs.
- **Local Claude Code session** (CLI) = implementation. Concrete design decisions are saved as `.md` prompt files in `claude/prompts/MMDD/` before being handed to the local session.
- **After implementation** — results are recorded in `claude/summary.md` (this file). Each entry captures what changed, what training showed, and any open issues.
- **Checkpoints** are saved to `data/raibot2_vertical_jump/<timestamp>/`. Each checkpoint directory contains a copy of all source files as they were at that training run.
