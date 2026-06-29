# Claude Code Prompt — Reward Renaming and Reward Configuration Update

Please apply the following reward-system changes carefully and **do not omit any item**.  
The goal is to rename rewards consistently, comment out selected rewards, and make a few targeted scalar changes.

## Main objective
Update the reward definitions and related configuration so that:
1. baseline regularization rewards are kept but renamed,
2. locomotion-only rewards are commented out,
3. jump-mode rewards are renamed by phase,
4. diagnostic rewards get tiny nonzero coefficients,
5. a few explicitly requested rewards/constants are additionally modified.

---

## 1) Keep these rewards, but rename them exactly as follows

These are used in both modes and should remain enabled.

- `joint_torque` -> `basic_joint_torque`
- `joint_speed` -> `basic_joint_speed`
- `smoothness` -> `basic_smoothness`
- `smoothness2` -> `basic_smoothness2`
- `joint_accel` -> `basic_joint_accel`

---

## 2) Locomotion mode only — comment out these rewards

These should be commented out.

- `cmd_linear`
- `cmd_angular`
- `air_time`
- `foot_slip`
- `foot_clearance`
- `nominal_joint_pos`
- `haa_joint_pos`
- `base_motion`

---

## 3) Rename jump-mode rewards exactly as instructed

### 3.1 Jump mode — transition rewards (one-time)

- `crouch_reward` -> `ph0_crouch_reward`
- `peak_height_reward` -> `ph2_peak_height_reward`

### 3.2 Jump mode — diagnostics (currently coeff 0)

For all three below, set a **tiny nonzero coefficient = `1e-4`**.

- `done_success`
- `done_fall`
- `done_timeout`

### 3.3 Jump mode — Phase 0 (prep)

- `prep_roll_stability` -> `ph0_prep_roll_stability`
- `prep_pitch_stability` -> `ph0_prep_pitch_stability`
- `prep_left_right_symmetry` -> `ph0_prep_lr_symmetry`
- `prep_time_penalty` -> `ph0_time_penalty`

### 3.4 Jump mode — Phase 1 (push / takeoff)

- `push_vertical_velocity_reward` -> `ph1_push_vertical_vel_reward`
- `push_roll_stability` -> `ph1_push_roll_stability`
- `push_pitch_stability` -> `ph1_push_pitch_stability`
- `push_left_right_symmetry` -> `ph1_push_lr_symmetry`
- `push_time_penalty` -> `ph1_push_time_penalty`

### 3.5 Jump mode — Phase 2 (flight)

- `flight_horizontal_drift_penalty` -> `ph2_flight_vel_drift_penalty`
- `flight_roll_stability` -> `ph2_flight_roll_stability`
- `flight_pitch_stability` -> `ph2_flight_pitch_stability`
- `flight_left_right_symmetry` -> `ph2_flight_lr_symmetry`

### 3.6 Jump mode — Phase 3 (landing)

- `landing_vel_reduction_reward` -> `ph3_landing_vel_reduction`
- `landing_roll_stability` -> `ph3_landing_roll_stability`
- `landing_pitch_stability` -> `ph3_landing_pitch_stability`
- `landing_left_right_symmetry` -> `ph3_landing_lr_symmetry`

---

## 4) Additional changes

Apply these too. These are mandatory.

- Comment out `ph3_landing_vel_reduction`
- Change `kNominalHeight = 0.54` to `referenceHeight = 0.3`

---

## 5) Implementation requirements

- Make the renaming consistent everywhere relevant:
  - reward registration / recording
  - reward coefficient lookup
  - curriculum usage if applicable
  - logging / wandb-visible reward names
  - any mode-specific reward lists or maps
- Do **not** silently skip names that appear only in one location.
- Keep behavior unchanged except for the explicitly requested renames / comment-outs / coefficient changes / constant rename-value change.
- Preserve code style and existing structure as much as possible.
- When commenting out rewards, use actual comments rather than deleting them outright, unless the surrounding code structure makes that clearly inappropriate.
- After editing, provide a concise summary of:
  1. which files were changed,
  2. which reward names were renamed,
  3. which rewards were commented out,
  4. where the diagnostic coefficients were changed to `1e-4`,
  5. where `kNominalHeight` was replaced by `referenceHeight = 0.3`.

---

## Exact source instructions to preserve

The following original instruction content must be fully respected:

```text
============================
REWARDS BY PHASE
============================

--- ALWAYS (both modes) ---
=> keep these but change their names as the following.
joint_torque -> basic_joint_torque
joint_speed -> basic_joint_speed
smoothness -> basic_smoothness
smoothness2 -> basic_smoothness2
joint_accel -> basic_joint_accel

--- LOCOMOTION MODE ONLY ---
=> comment out these rewards.
cmd_linear
cmd_angular
air_time
foot_slip
foot_clearance
nominal_joint_pos
haa_joint_pos
base_motion

Now change the name of the jump mode rewards as instructed.

--- JUMP MODE: TRANSITION (one-time) ---
crouch_reward         (Phase 0 -> 1)    -> ph0_crouch_reward
peak_height_reward    (Phase 2 -> 3)    -> ph2_peak_height_reward

--- JUMP MODE: DIAGNOSTICS (coeff 0) ---
-> give tiny nonzero coefficient 1e-4 for all three
done_success
done_fall
done_timeout

--- JUMP MODE: PHASE 0 (prep) ---
prep_roll_stability -> ph0_prep_roll_stability
prep_pitch_stability    -> ph0_prep_pitch_stability
prep_left_right_symmetry    -> ph0_prep_lr_symmetry
prep_time_penalty   -> ph0_time_penalty

--- JUMP MODE: PHASE 1 (push / takeoff) ---
push_vertical_velocity_reward   -> ph1_push_vertical_vel_reward
push_roll_stability     -> ph1_push_roll_stability
push_pitch_stability    -> ph1_push_pitch_stability
push_left_right_symmetry    -> ph1_push_lr_symmetry
push_time_penalty   -> ph1_push_time_penalty

--- JUMP MODE: PHASE 2 (flight) ---
flight_horizontal_drift_penalty     -> ph2_flight_vel_drift_penalty
flight_roll_stability       -> ph2_flight_roll_stability
flight_pitch_stability      -> ph2_flight_pitch_stability
flight_left_right_symmetry  -> ph2_flight_lr_symmetry

--- JUMP MODE: PHASE 3 (landing) ---
landing_vel_reduction_reward    -> ph3_landing_vel_reduction
landing_roll_stability      -> ph3_landing_roll_stability
landing_pitch_stability     -> ph3_landing_pitch_stability
landing_left_right_symmetry -> ph3_landing_lr_symmetry


# Additional changes
- comment out ph3_landing_vel_reduction
- change kNominalHeight = 0.54 as referenceHeight = 0.3
```

---

## Output format requested from you

At the end, respond with:
- a short patch summary,
- any ambiguity you encountered,
- and the exact final reward-name mapping list.