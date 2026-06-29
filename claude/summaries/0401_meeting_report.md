# Meeting Report — Vertical Jump RL: Design, Failures, and Debugging

**Date:** 2026-04-01
**Context:** raibo2 vertical jump training using asymmetric actor-critic PPO in RaiSim

---

## 1. Observation Space

The policy receives a **50-dimensional proprioceptive observation** per step (no exteroception):

| Component                                            | Dim | Notes                                   |
|------------------------------------------------------|-----|-----------------------------------------|
| Command (velocity targets)                           | 3   | forward / lateral / yaw rate            |
| Body orientation (world-z column of rotation matrix) | 3   | gravity direction in body frame         |
| Body angular velocity                                | 3   | body frame                              |
| Joint angles                                         | 12  | all 12 leg joints                       |
| Joint velocities                                     | 12  | all 12 leg joints                       |
| Previous PD target (action)                          | 12  | last commanded joint positions          |
| Jump phase one-hot                                   | 5   | phases 0–4 encoded as binary indicators |

The **critic** additionally receives estimated privileged state (8-dim) such as terrain/friction parameters.

The actor uses a **recurrent encoder** (GRU, hidden dim 128) feeding a mapper MLP [256, 128] to output the 12-joint action, allowing the policy to reason over history without explicit history stacking.

Actions are scaled position targets: `pTarget = actionMean + action * actionStd` where `actionStd = 0.1 rad` and `actionMean` is the nominal standing pose.

---

## 2. Overall Code Structure

The training loop is structured as follows:

```
Python (PPO, runner.py)
  └─ C++ env (trainManager.hpp) via PyBind11
       ├─ accumulateSim()     — physics substeps (4 substeps per control step)
       ├─ afterStep()         — sync contacts, velocities
       ├─ updateJumpPhase()   — FSM transition logic
       ├─ updateReward()      — compute all reward terms
       └─ isTerminalState()   — episode end conditions
```

Reward kernel: `total = positiveSum * exp(0.1 * negativeSum)`
This multiplicative form means reduced negative penalties amplify positive rewards.

Curriculum system: scalars `terrain`, `command`, `state`, `correction` each ramp from 0→1 over training. Reward coefficients use `start >> end` in `cfg.yaml` and are linearly interpolated by the curriculum factor.

---

## 3. Version 1 — 4-Phase Design (0325–0327)

### 3.1 Phase Structure

```
Phase 0: Prep      — stable stance, all feet in contact
Phase 1: Push      — build upward velocity
Phase 2: Flight    — all feet airborne
Phase 3: Land      — re-establish contact
```

Transitions were forward-only (enforced by `RSFATAL_IF(nextPhase <= jumpPhase_)`).

### 3.2 Key Design Iterations (March 25–27)

**0325 — Initial design:**
- Phase-indexed reward terms (prep_*, push_*, flight_*, landing_*)
- Prep stability rewards: roll, pitch, foot contact
- Push: vertical velocity reward + joint/smoothness penalties
- Flight: height reward at phase entry (one-time)
- Landing: stable contact reward, left-right symmetry
- Time penalties on prep and push phases (raw `phaseTimer` initially)

**0325 — Iteration 2 (claude_jump_reward_mod_prompt):**
- Changed time penalty to excess-only: `max(0, phaseTimer - threshold)` — removes pressure to rush early
- Episode length increased from default to 5 seconds
- Fixed rewards (not curriculum): vertical velocity, height, landing rewards, time penalties
- Commented out angular/linear velocity penalties in prep, joint limit penalties in push/landing
- All other jump rewards curriculumized via `start >> end`

**0325 — Iteration 3 (jump_reward_modify_2):**
- Made terminal penalty phase-dependent: `-1.0 >> -5.0` for phase 1+, `-10.0` for phase 0
  - Rationale: robot in later phases has already shown good behavior, smaller penalty fair
- Removed problematic landing terms (height-gated landing reward causing instability)

**0325 — Monotonic fix:**
- Added strict forward-only FSM: phase can only increment, never decrement
- Removed any backward transition paths

**0326 — Jump mods:**
- Replaced raw body height observation with foot height observations (more informative for contact)
- Added phase one-hot to observation (45 → 49 dims; later 50 with 5-phase)
- Replaced phase0→phase1 binary height reward with crouch-depth-proportion reward
- Added `success` terminal state (landed stably): gives positive terminal reward

**0326 — Strict sequential FSM:**
- Removed a shortcut transition (phase 1 → phase 3 skip) that was allowing the robot to bypass push
- Enforced strict 0→1→2→3 sequence

**0327 — Reward renaming:**
- Renamed all reward terms with `basic_` prefix for regularization terms
- Added `ph`-indexed names (ph0_*, ph1_*, ...) for jump-specific rewards
- Added tiny diagnostic coefficients (`1e-4`) for `done_success`, `done_fall`, `done_timeout` — visible in wandb but negligible training signal

### 3.3 V1 Failures

**Problem 1: Vertical velocity reward overwhelmed policy**
The push phase vertical velocity reward was the dominant signal. The robot learned to maximize time in push phase rather than actually jumping. It kept one foot in contact to avoid triggering the `allFeetAirborne()` flight transition, dragging the foot along the ground.

**Problem 2: No flight phase entry**
Because the robot actively avoided flight (easier to keep collecting push reward than to commit to a jump), the `flight_absolute_height_reward` and `landing_max_height_task_reward` were rarely experienced. The policy never learned to complete a full jump.

**Problem 3: Lack of stability during push**
The robot developed a pushing motion but with poor body orientation control. Roll/pitch penalties were insufficient to enforce a stable vertical jump.

---

## 4. Version 2 — 5-Phase Design (0330–present)

### 4.1 Phase Structure

```
Phase 0: Prep    — stabilize from initial state, all feet in contact, low roll/pitch
Phase 1: Crouch  — lower body from prep height, all feet in contact
Phase 2: Push    — build upward vertical velocity (world z-axis)
Phase 3: Flight  — airborne, maximize peak height
Phase 4: Land    — re-establish stable contact
```

Key design changes from V1:
- Inserted **crouch** phase between prep and push — forces the robot to load its legs before jumping
- Phase 2→3 transition triggers when **≤1 foot** in contact (not requiring all feet airborne, to allow one foot to push last)
- Full-airborne event inside phase 3 gives a **one-time reward** (`ph3_all_airborne_reward`) when all feet leave ground
- Vertical velocity measurement uses **world-frame z-component** of base linear velocity (unambiguous)
- `initial_state_rand: True` with no velocity randomization — robot starts from mildly perturbed poses, learns prep stance on its own
- Phase 0→1 requires stable condition to hold for **0.5 s** (prevents accidental early transitions)

### 4.2 Reward Design (V2)

| Phase      | Reward Terms                                             | Type                         |
|------------|----------------------------------------------------------|------------------------------|
| 0 (Prep)   | roll stability, pitch stability, LR symmetry             | dense, curriculum            |
| 0 (Prep)   | time penalty (excess beyond 2.0 s)                       | dense, fixed                 |
| 1 (Crouch) | roll stability, pitch stability, LR symmetry             | dense, curriculum            |
| 1 (Crouch) | crouch depth reward (drop from ph0_height toward 0.25 m) | dense, curriculum            |
| 1 (Crouch) | eval_crouch_depth (one-time at phase 1→2)                | transition, fixed            |
| 1 (Crouch) | time penalty (excess beyond 1.0 s)                       | dense, fixed                 |
| 2 (Push)   | vertical velocity (world z)                              | dense, curriculum            |
| 2 (Push)   | roll, pitch, LR symmetry                                 | dense, curriculum            |
| 2 (Push)   | eval_vertical_velocity (one-time at phase 2→3)           | transition, fixed            |
| 3 (Flight) | all-airborne one-time reward                             | one-time event               |
| 3 (Flight) | velocity drift penalty, roll, pitch, LR symmetry         | dense, curriculum            |
| 3 (Flight) | peak height reward (one-time at phase 3→4)               | transition, fixed            |
| 4 (Land)   | roll, pitch, LR symmetry                                 | dense, curriculum            |
| All        | basic joint torque, speed, accel, smoothness             | dense, curriculum (optional) |

### 4.3 V2 Failures and Debugging

The robot developed a **"weird twist and free-fall"** behavior starting around iteration 200. It entered phase 1 (crouch), twisted its legs sideways, and allowed the body to fall under gravity before terminating.

**Root cause analysis — three layered bugs:**

---

**Bug 1: `ph1_crouch_depth_reward` not gated on foot contact**

The crouch depth is defined as `ph0_height - gc_z`. If the robot lifts all four feet, the body drops freely under gravity, increasing `gc_z_drop` without any actual crouching. This gave free reward for free-fall.

*Fix:* Gate the crouch depth reward on `allFeetInContact()` — no reward if any foot is airborne.

Additionally, `maxCrouchDepthPhase1_` (used for the transition evaluation reward `ph1_eval_crouch_depth`) was not being updated during phase 1. Fixed by adding the tracking line before the reward record call.

---

**Bug 2: Asymmetric terminal penalty created incentive to enter phase 1 and fall**

Terminal penalty in phase 0: `-10.0` (fixed)
Terminal penalty in phase 1+: initialized to `-1.0`, ramping to `-5.0` after curriculum update

This meant: entering phase 1 and immediately falling cost only `-1.0` at the start of training, while falling in phase 0 cost `-10.0`. The robot learned to enter phase 1 (easy — PD settles to stable stance quickly) and then fall cheaply.

Phase 0 exit stability rewards (`ph0_prep_roll_stability`, etc.) were only `0.5` per step. At `control_dt = 0.01 s`, falling after entering phase 1 quickly was still net-profitable versus staying in phase 0.

*Fix:* Equalize terminal penalty across all phases — always use `terminalRewardCoeff_ = -10.0` regardless of current phase. Initialized `terminalRewardPhase1Coeff_` to `-5.0` (matching cf=0 curriculum value) for consistency, but it is no longer used in terminal detection.

---

**Bug 3: Phase 1→2 transition condition was too strict (robot trapped in phase 1)**

The original phase 1→2 transition required `crouchFraction ≥ 0.5`, meaning the robot had to lower its base halfway from `ph0_height` to `0.25 m` before being allowed to push. Early in training this is a hard skill. The robot could not exit phase 1 and accumulated time penalties indefinitely, making falling (expensive but finite) preferable to being stuck.

*Fix:* Relax exit threshold to `crouchFraction > 0.05` with a 0.5 s duration requirement. The robot can exit with minimal crouch, then naturally deepen the crouch once it learns that more crouch depth yields better transition evaluation reward.

---

**Remaining status:**
After all three fixes, training is ongoing. The working reference run (`2026-03-31-21-56-41`) used the same code with stability rewards at `0.5 >> 2.0` and push vertical velocity enabled (`0.2 >> 1.0`). Investigation continues on whether the free-fall behavior is fully eliminated.

---

## 5. Summary Table

| Item              | V1 (4-phase)                                         | V2 (5-phase)                                                                  |
|-------------------|------------------------------------------------------|-------------------------------------------------------------------------------|
| Phases            | prep / push / flight / land                          | prep / crouch / push / flight / land                                          |
| Push trigger      | all feet airborne                                    | ≤1 foot in contact                                                            |
| Crouch            | no                                                   | yes, dedicated phase with depth reward                                        |
| Vertical velocity | any upward velocity (body frame ambiguous)            | world z-axis component                                                        |
| One-hot phase obs | 4-bit                                                | 5-bit                                                                         |
| Main failure      | robot drags foot, never commits to full jump         | robot free-falls in crouch phase                                              |
| Root causes       | vvel reward too dominant, no cost to staying in push | asymmetric terminal, depth reward not gated on contact, phase 1 exit too hard |
| Status            | discontinued                                         | debugging ongoing                                                             |

---

## 6. Key Lessons

1. **Multiplicative reward kernel amplifies negative reward reduction** — reducing negative terms is equivalent to increasing positive ones. Any exploit that reduces torque/velocity penalties (like free-fall with unloaded legs) is inadvertently rewarded.

2. **Asymmetric terminal penalties create phase-transition incentives** — if falling is cheaper in a later phase, the robot learns to enter that phase and fall. All phases should have equal (or greater) terminal costs.

3. **Exit conditions must be reachable early in training** — if a phase exit requires a skill that hasn't been learned yet, the robot gets trapped and may prefer terminal states over time penalties.

4. **One-time transition rewards decouple phase completion from time in phase** — they reward successful transitions without encouraging the robot to rush or stall within a phase.

5. **World-frame vs. body-frame velocity** — vertical velocity should always be measured in world frame to avoid ambiguity with body tilt during push.
