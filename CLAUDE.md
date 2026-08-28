# CLAUDE.md — Raibo2 Jump Training Repo

## Preamble

This repo is the workspace of an undergraduate researcher at RAILab (KAIST, Prof. Jemin Hwangbo) developing **in-place vertical jumping** for the **Raibo2 quadruped robot**. The framework is RaiSim-based physics simulation with a PPO reinforcement learning loop written in PyTorch. The approach is **reward shaping only** — no trajectory tracking, no motion imitation, no reference motion. A full jump cycle (stand → push → flight → landing) is reliably discovered and trained with height/velocity command conditioning (`CommandCurriculum`) already active. The current focus is **Motor Operating Range (MOR) / torque compliance**: ensuring the policy's torque demand never exceeds real hardware limits. As of the most recent session, reward-shaping-only MOR compliance was found to be fundamentally insufficient for this task (jump-height reward is directly monotonic in torque demand), so a hard action-level torque clip is now the primary enforcement mechanism, and a further pivot toward a substep-resolution torque-command deployment architecture is planned but not yet implemented — see the last entries of `claude/summary.md` before trusting anything here as "final."

---

## Read These First

Before making any changes in a new session, read:

1. `claude/summary.md` — chronological log of all sessions, decisions, and open issues (long; read the last few dated entries first for current state)
2. `claude/summaries/MMDD.md` — per-day detailed logs that `claude/summary.md`'s condensed entries reference as "see `claude/summaries/MMDD.md` for full detail"
3. `claude/prompts/reward_structure.md` — mechanism-level formulas for curriculum factor updates and reward coefficient interpolation (still accurate; its example term *names* are stale, the math is not)

This file (`CLAUDE.md`) itself drifts out of date faster than the code changes — if something here contradicts `cfg.yaml`/`trainManager.hpp`/`raibotController.hpp`, the code wins; flag the mismatch and update this file.

---

## Repo Architecture

| File | Role |
|---|---|
| `raisimGymTorch/env/envs/rsg_raibot/train/runner.py` | Main PPO training loop. Constructs actor (`MLPActorNetwork`, wrapped in the generic `RecurrentActor` PPO-framework class — **not actually recurrent**, see Observation section), critic (plain MLP), PPO, and runs training iterations. Logs to wandb with phase-grouped reward sections. Saves checkpoint + all key source files every `eval_every_n` updates. |
| `raisimGymTorch/env/envs/rsg_raibot/Environment.hpp` | RaisimGymEnv subclass. Thin glue: constructs world, robot, terrain, controller, manager. `step()` runs the inner sim loop. `updateInputs()` propagates max-height command and jump-toggle signal from manager → controller each step. |
| `raisimGymTorch/env/envs/rsg_raibot/raibotController.hpp` | Robot interface: builds the history-stacked observation vector, scales and applies actions as PD targets, applies the hard MOR action clip (`advance()`), exposes max-height/jump-toggle setters. |
| `raisimGymTorch/env/envs/rsg_raibot/trainManager.hpp` | Core training logic (~2400 lines). Cyclic 4-phase jump FSM (`updateJumpPhase`, `enterPhase`, `updateJumpToggle`), all reward computation (`updateReward`, `updateJumpReward`), domain randomization, curriculum update, terminal detection (`isTerminalState`). |
| `raisimGymTorch/env/envs/rsg_raibot/commandCurriculum.hpp` | `CommandCurriculum` class: eval-only, quality-gated advancement of 5 independent command limits (height, ±x, ±y velocity). Separate mechanism from the `Curriculum`/reward-coefficient system in `cfg.yaml`'s `curriculum:` block — do not confuse the two. |
| `raisimGymTorch/env/envs/rsg_raibot/cfg.yaml` | All hyperparameters: num_envs, dt, flags, RSI/jump-command timing, `command:` block (CommandCurriculum params), reward-coefficient curriculum schedules, and reward coefficients with `start >> end` curriculum syntax. |
| `raisimGymTorch/env/envs/rsg_raibot/robot/robotParameter.hpp` | Robot physical constants + `motor::getSaturatedTorqueAtMotorSpeed()` — the speed-dependent torque-saturation curve used both by the MOR action clip in `raibotController.hpp` and by the `basic_MOR` reward term. |
| `raisimGymTorch/env/envs/rsg_raibot/train/model.py` | Network definitions: `MLPActorNetwork` (current actor — history-stacked input, no recurrence), `RecurrentActorNetwork`/GRU code (kept for `test`-mode loading of old checkpoints, not used by current training), `evaluate()` for eval/test mode. |
| `raisimGymTorch/env/envs/rsg_raibot/train/debug.py` | Single-env visualizer and per-phase reward debugger. Loads saved checkpoint cfg, restores `CommandCurriculum` limits from `command_limits.csv`, supports live per-axis (h/x/y) command override, TensorBoard torque/speed/phase telemetry, substep telemetry. |
| `raisimGymTorch/env/envs/rsg_raibot/train/tester.py` | Free-running long-episode playback tool (distinct from `debug.py`): success terminal and auto-termination disabled, FSM cycles Stand→Push→Flight→Land→Stand indefinitely; force a jump with `1`, change commands live, `r` to reset. Use this to just *watch* a trained policy jump repeatedly. |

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

### Network architecture: MLP, not GRU

The actor is currently **`MLPActorNetwork`** (`train/model.py`) — a plain MLP, `[512, 256, 128]` (`cfg.yaml: mlp_net.actor.architecture`), with no recurrent state at all. It is wrapped in `RecurrentActor`, a generic PPO-framework class name inherited from when the actor really was a GRU — that name is legacy and does not imply recurrence. Temporal information instead comes from **explicit history stacking** (see below). The critic is also a plain MLP, `[512, 256, 128]`, configured (confusingly) under the `recurrent_net.critic.architecture` cfg key — also legacy naming, also not recurrent. `RecurrentActorNetwork` (the old GRU actor) still exists in `model.py` purely so `test` mode can load pre-MLP checkpoints; it is not used in current training.

### Actor Observation (257-dim: `CMD_DIM(5) + 6 × PROPRIO_DIM(42)`)

`raibotController::CMD_DIM = 5`, `PROPRIO_DIM = 42`, history window = 6 contiguous frames `{0,1,2,3,4,5}` (0–0.05 s at `control_dt = 0.01 s`).

| Slice | Content | Stacked across history? |
|-------|---------|---------|
| `[0:5]` | Command: `[max_height, vx, vy, yaw_rate (body frame), jump_command_signal]` | No — current frame only |
| per 42-dim frame | `[0:3]` body orientation (world z-axis in body frame) | Yes, 6 frames |
| | `[3:6]` body angular velocity (body frame) | Yes |
| | `[6:18]` joint angles (12) | Yes |
| | `[18:30]` joint velocities (12) | Yes |
| | `[30:42]` previous action — the **raw, pre-MOR-clip** scaled action, not the clipped PD target actually sent | Yes |

**Ground-truth jump phase is NOT in the actor observation** (removed 07-14, per mentor feedback: real hardware has no ground-truth phase signal, so the actor shouldn't condition on one). Its replacement is the **jump command signal** (`cmdCurrent_[4]`, `raibotController::setJumpToggle()`): a continuous, hardware-deployable `[0,1]` value — `1.0` the instant a jump command fires, decaying linearly to `0.0` over `kJumpToggleDuration_` (3 s), and `0.0` throughout Stand. It is derived purely from internal FSM timing (`trainManager::getJumpToggle()`), never from contact sensing.

The `previous action` channel deliberately stores the actor's **raw** (pre-clip) output, not what was actually sent to the joint — so the actor can tell "I asked for something that got overridden" from "I asked for exactly this," which is what lets `basic_MOR`'s penalty mean anything (see MOR Action Clipping below).

### Critic Additional Observations (asymmetric, 22-dim, privileged, non-stacked)

Critic input = actor observation (257) + `asymObsDim = 22` = **279-dim total**. The 22 extra values: body linear velocity, world frame (3) · body height above ground (1) · foot GRF, body frame, 3D × 4 feet (12) · ground-truth jump phase as a 2-value sinusoidal embedding `(cos θ, sin θ)` for stand/push/flight/land (2) · ground-truth foot contact bool × 4 feet (4). None of this reaches the actor.

### Action Space

- **12-dim** joint position targets (one per joint)
- **Scaling:** `pTarget12 = action × actionStd + actionMean`
  - `actionMean` = nominal standing pose (`gc_init_.tail(12)`) **plus a fixed 7° HAA outward flare bias** (LF/LH +7°, RF/RH −7°) — mentor feedback, speeds up push-motion discovery
  - `actionStd` = 0.5 rad (constant for all joints)
- PD gains: Kp = 100, Kd = 0.5 for all joints

`actionStd = 0.5` is mandatory for jump: deep crouch requires large HFE/KFE excursions from nominal, only reachable at large σ multiples with 0.5. Reducing it makes deep crouch kinematically unreachable. **Do not reduce below 0.5.**

### MOR action clipping (added 2026-08-06 — the actual safety mechanism)

`raibotController::advance()` reads the joint's *current* position/velocity and back-solves, per joint, the PD target that yields exactly the motor's speed-dependent saturated torque (`robot::raibo2::motor::getSaturatedTorqueAtMotorSpeed()`, same curve used by `basic_MOR`) using the implicit-PD formula RaiSim itself uses. Only the PD target actually sent to `setPdTarget()` is overwritten — the actor's raw scaled output (`pTarget12_`) is left untouched and is what feeds the "previous action" observation channel and the `basic_MOR` reward's raw-demand input. This is now the **only** hard MOR enforcement (it replaced an older torque-space clip inside `trainManager::simulate()`, which is now disabled) — `basic_MOR` itself is a soft shaping reward on top, not a guarantee. See "MOR is not solved by reward shaping alone" under Key Constraints.

---

## Reward Structure Summary

The reward kernel is a **plain sum** of all active terms: `total = Σ (raw_value × coefficient)` (`rewardKernelFunction()` sums, `getReward()` = `rewards_->sum()` — confirmed in code, this is not and never was multiplicative in the live implementation). Every reward term is recorded each step — phase-inactive terms are explicitly set to 0. Curriculum linearly interpolates each coefficient from its `start` value toward its `end` value as the curriculum factor grows from its initial value toward 1.0. For full formulas see `claude/prompts/reward_structure.md`.

### Currently active terms (`cfg.yaml: environment.reward`)

Always active (all 4 phases) unless noted:
- `cmd_angular` — squared yaw-rate tracking error penalty
- `basic_joint_torque`, `basic_joint_speed` — mean-over-12-joints quadratic penalties
- `basic_MOR` — penalizes raw (pre-clip) PD torque demand exceeding the motor's speed-dependent boundary; **soft signal only, see MOR note below**
- `basic_smoothness` — squared pTarget delta between consecutive steps
- `basic_haa_pos` / `basic_hfe_pos` / `basic_kfe_pos` — quadratic deviation from the current phase's target pose (`gc_init_`/`gc_push_`/`gc_flight_`/`gc_land_`), mean over 4 legs, 5× weighted in Flight
- `basic_orientation`, `basic_roll_pitch`, `basic_drift`, `basic_foot_slip`, `basic_joint_symmetry`
- `basic_foot_contact` — Stand/Push/Land only (despite the `basic_` prefix; Flight is genuinely airborne by design) — merges the old per-phase foot-contact terms

Push-only: `ph1_push_vert_vel_aligned`, `ph1_push_vert_accel_aligned`, `ph1_push_crouch`, `ph1_push_torque_imbalance_type`.

Flight-only: `ph2_flight_vel`.

Stand and Land have **no remaining phase-exclusive reward terms** — their old dedicated orientation/nominal-pose/foot-contact terms were folded into the `basic_*` terms above.

**MOR is not solved by reward shaping alone:** jump-height maximization is directly monotonic in torque demand (unlike, e.g., a backflip's discrete-achievement reward structure, which can coexist with a compliant trajectory). At high height commands the policy will demand 130–200+ Nm regardless of `basic_MOR`'s coefficient. The hard action-level clip in `raibotController::advance()` is what actually prevents violation; `basic_MOR` only shapes behavior around it. Don't rely on retuning `basic_MOR`'s coefficient alone to "fix" MOR compliance.

---

## Curriculum System (two separate systems — do not conflate)

### 1. Reward-coefficient curriculum (`Curriculum` class, `cfg.yaml: curriculum:` block)

Each entry has format `[start_iter, initial_factor, pow]`. Each PPO update after `start_iter`, the factor updates as `factor = factor ^ pow`. Because `factor ∈ (0,1)` and `pow ∈ (0,1)`, this is monotonically increasing toward 1.0. Reward coefficient is then `coeff = factor × (end − start) + start`, which interpolates from `start` toward `end`. A `start >> end` reward coefficient starts exactly at `start` on initialization; after the first update it jumps to `initial_factor × (end − start) + start` and never re-passes through `start`.

Curricula actually referenced by `trainManager::curriculumUpdate()` today: `correction`, `near_zero_start`, `slow`, `command`, `terrain`, `state`, `noise`. `slow` (`[0, 0.0001, 0.997417]`, added 07-27) is deliberately much slower than `near_zero_start` — `factor(iter=1000) ≈ 0.50` vs. `near_zero_start`'s ~99.6% — used for `basic_MOR` and `basic_joint_symmetry`, both found to block early push/crouch discovery when ramped at `near_zero_start`'s pace. (`cfg.yaml` still defines `stand`/`push` curriculum entries from an earlier design; they are currently **unreferenced dead entries**, not applied to anything.)

### 2. `CommandCurriculum` (`commandCurriculum.hpp`) — command-sampling range, not reward coefficients

Advances 5 independent command limits — `lim_h` (height), `lim_px`/`lim_nx` (forward/backward velocity), `lim_py`/`lim_ny` (lateral velocity) — **eval-only** (greedy policy, every `eval_every_n` iterations, buffers cleared before each eval so training-rollout noise never contaminates it). A limit advances only if, over that eval: (1) overall success rate ≥ `success_threshold` (0.90), AND (2) that axis's own quality-pass rate ≥ `quality_rate` (0.85). Height quality is a takeoff-velocity-derived window (`quality_threshold_h_vel`), not a flat height ratio, so it naturally widens at higher commanded heights. Current cfg: `h_start=0.8m`, `h_max=1.6m` (so `lim_h` ranges 0 → 0.8, giving achievable `h_cmd ∈ [0.8, 1.6]`), `advance_delta_h=0.01m`, `advance_delta_x=0.05m`; lateral/backward deltas are currently 0 (frozen, not advancing).

---

## RSI (Reference State Initialization)

Episodes start in one of the 4 FSM phases per `cfg.yaml: rsi.phase_ratio = [0.18, 0.5, 0.14, 0.18]` (stand/push/flight/land), pre-`lim_h`-advance. The push slice is further split 50/50 (`kPushStandFrac_`) between starting from `gc_init_` ("push-from-stand") and `gc_push_` (full crouch), for extra crouch-from-standing practice volume. Distinct target/RSI poses per phase, all defined in `trainManager::create()`:
- `gc_init_` — nominal standing (no flare)
- `gc_push_` — crouch: HAA ±10° flare, HFE ≈70°, KFE ≈−110°
- `gc_takeoff_` — Flight-start RSI: HAA ±7°, HFE ≈15°, KFE ≈−30°, plus a sampled takeoff vertical velocity
- `gc_flight_` — HAA ±7° flare, HFE/KFE at nominal; also the Land-start RSI pose (with **zero** velocity, isolating land→stand recovery from impact absorption)
- `gc_land_` — currently identical to `gc_flight_`

`initial_state_rand` adds ±7° joint noise around the RSI pose for Stand-start/push-from-stand/Land-start episodes.

---

## FSM Overview

The jump FSM is a **fixed 4-phase cycle**, not forward-only: `Stand(0) → Push(1) → Flight(2) → Land(3) → Stand(0) → ...`, enforced by `enterPhase()`'s `RSFATAL_IF(nextPhase != kNextPhase_[jumpPhase_])` against the adjacency array `kNextPhase_ = {1,2,3,0}`. The 3→0 (Land→Stand) transition is a **required, expected part of every cycle**, not a regression bug — this differs from the old "forward-only, no regression" design.

| Phase | Name | Transition Condition |
|-------|------|---------------------|
| 0 | Stand | Jump command fires after a randomized delay sampled at Stand entry (`jump_command.delay_min/max`, tighter `_late` window once `lim_h` has advanced) → Push. `tester.py` can disable this and force phases manually. |
| 1 | Push | All 4 feet airborne with `vz > 0` for 0.02 s, **and** `phaseTimer_ ≥ kPushPhaseMinDuration_` (0.08 s) → Flight. |
| 2 | Flight | Any foot in contact while descending (`vz < 0`) for 0.02 s → Land. |
| 3 | Land | **Not** triggered by foot stability. The jump-toggle timer (`jumpToggle_`/`jumpToggleTimer_`) forces this transition unconditionally once `kJumpToggleDuration_` (3.0 s, fixed) has elapsed since the jump command fired — regardless of foot contact at that instant. `landingStableDuration_` (≥0.5 s stable-contact streak, read *before* the forced transition) then classifies the outcome: stable → success; not stable → terminal penalty. |

`jumpToggle_` (bool) is `1` throughout Push/Flight/Land and `0` throughout Stand, always, set atomically at both transitions. `getJumpToggle()` derives the continuous `[0,1]` actor-facing signal from it (see Observation section).

### Episode outcomes (`jumpDoneReason_`)

| Code | Meaning | Terminal reward |
|---|---|---|
| 1 | Success — landed stably within the toggle window | **+70** (`kSuccessTerminalReward`) |
| 2 | Non-foot body contact with something external (true self-collision between the robot's own links is explicitly exempted — not terminal) | −30 |
| 3 | Timeout (episode ran full `max_time` without success/fail) | −30 |
| 4 | Flip: `rot(2,2) < 0`, i.e. >90° tilt in roll or pitch | −30 |
| 5 | Crouch-too-low: body height < `kCrouchHeightFloor_` (0.2 m), any phase | −30 |
| 6 | Push-phase timeout: `phaseTimer_ > kPushPhaseTimeout_` (1.25 s) without reaching Flight | −30 |
| 7 | Flight-too-short: Flight visit shorter than `kMinFlightDuration_` (0.28 s) before reaching Land (exempts genuine Flight-start RSI episodes) | −30 |
| 8 | Not stable in toggle: jump-toggle window expired in Land without 0.5 s of stable 4-foot contact | −30 |

`terminalRewardCoeff_ = −30` is flat across every failure reason (2, 3, 4, 5, 6, 7, 8) — **asymmetric terminal penalties across failure modes were the source of a major past training exploit; keep this flat.**

---

## Key Constraints (Do Not Violate)

- **Do not add trajectory tracking, motion imitation, or precomputed reference motion** — the entire approach is reward shaping only. (A reference-motion bootstrap was tried and reverted 05-23/24 — see `claude/summary.md`.)
- **Do not restructure the FSM** without explicit instruction. The 4-phase cycle and its `kNextPhase_` adjacency guard are load-bearing; both the old forward-only design and the current cyclic-with-toggle design exist specifically to close exploits found the hard way — read the relevant `claude/summary.md`/`claude/summaries/` history before touching `enterPhase()`, `updateJumpPhase()`, or `updateJumpToggle()`.
- **Do not modify `runner.py` or `model.py`** unless explicitly asked.
- **Every new reward term must appear in both `trainManager.hpp` and `cfg.yaml`** — a term recorded in C++ without a cfg entry will crash at reward initialization; a cfg entry without a record call will be allocated but always zero.
- **After any `.hpp` change, recompile before running training.** Forgetting this means the old binary runs with the new cfg — produces silent, confusing mismatches.
- **Do not reduce `actionStd` below 0.5** — deep crouch requires it.
- **Do not weaken or remove the MOR action clip in `raibotController::advance()`** without understanding why it exists: `basic_MOR` (reward shaping) alone was found insufficient to guarantee torque compliance for this task (2026-08-07/08 finding) — the hard clip is the actual safety mechanism, not a redundant belt-and-suspenders addition.
- **Do not equalize terminal penalties across failure modes differently from the current flat −30** — asymmetric terminal rewards were the source of a major training exploit (bug documented 0405); this constraint predates and survives the FSM's 07-29 cyclic/jump-toggle redesign.

---

## Naming Conventions

Reward term names follow the pattern: `ph{N}_{phase_name}_{description}` for phase-specific terms, and `basic_{description}` for universal (or near-universal — see `basic_foot_contact`, which is phase-gated despite the prefix) regularizers.

Current examples: `ph1_push_vert_vel_aligned`, `ph1_push_crouch`, `ph2_flight_vel`, `basic_joint_torque`, `basic_MOR`, `basic_haa_pos`.

New reward terms must be added in **two places simultaneously**:
1. `trainManager.hpp` — `rewards_->record("name", raw_value)` in both the active-phase block and the else-branch (recording 0.f when inactive)
2. `cfg.yaml` under `environment.reward:` — either a fixed scalar or `start >> end` for curriculum

If the term uses curriculum, also add `rewards_->applyCurriculum("name", curriculum_factor)` in `trainManager::curriculumUpdate()`.

---

## Workflow

- **This Claude chat session** (claude.ai) = research discussion, reward design, debugging analysis, planning. Code changes are discussed and written here as prompts/diffs.
- **Local Claude Code session** (CLI) = implementation. Concrete design decisions are saved as `.md` prompt files in `claude/prompts/` before being handed to the local session.
- **After implementation** — results are recorded in `claude/summary.md` and/or `claude/summaries/MMDD.md`. Each entry captures what changed, what training showed, and any open issues.
- **Checkpoints** are saved to `data/raibot2_vertical_jump/<timestamp>/`. Each checkpoint directory contains a copy of all key source files as they were at that training run, plus `command_limits.csv` (per-eval `CommandCurriculum` state, used by `debug.py` to restore limits matching a checkpoint's iteration).
