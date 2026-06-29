# Jump Phase Logic and Reward Terms

## Phase Logic

### Phase 0 — Preparation
**Goal:** bring the robot into a stable and symmetric pre-jump state.

**Transition: 0 -> 1**
Move to Phase 1 when all of the following are satisfied for a short duration:
- all four feet are in contact with the ground
- roll and pitch are below thresholds
- left-right asymmetry is below a threshold

---

### Phase 1 — Push-off
**Goal:** generate upward motion for takeoff.

**Transition: 1 -> 2**
Move to Phase 2 when all four feet are off the ground for a short duration.

---

### Phase 2 — Flight
**Goal:** maintain height and stable body posture while airborne.

**Transition: 2 -> 3**
Move to Phase 3 when at least one foot re-establishes ground contact for a short duration.

---

### Phase 3 — Landing
**Goal:** reduce impact and recover a stable landing posture.

---

## Reward Terms

### Phase 0 — Preparation
- `prep_roll_stability`  
  // keep body roll small during preparation
- `prep_pitch_stability`  
  // keep body pitch small during preparation
- `prep_left_right_symmetry`  
  // encourage left-right symmetric body and leg configuration
- `prep_base_angular_velocity_penalty`  
  // reduce body angular motion before takeoff
- `prep_base_linear_velocity_penalty`  
  // reduce unnecessary body linear motion before takeoff
- `prep_time_penalty`  
  // optional penalty to avoid spending too long in Phase 0

### Phase 1 — Push-off
- `push_vertical_velocity_reward`  
  // reward upward vertical velocity only when it exceeds a positive threshold
- `push_roll_stability`  
  // keep body roll small during push-off
- `push_pitch_stability`  
  // keep body pitch small during push-off
- `push_left_right_symmetry`  
  // maintain left-right symmetry while generating takeoff force
- `push_joint_limit_penalty`  
  // discourage pushing joints too close to their limits
- `push_action_smoothness_penalty`  
  // optional regularizer to reduce overly abrupt action changes
- `push_time_penalty`  
  // penalize lingering too long in Phase 1

### Phase 2 — Flight
- `flight_absolute_height_reward`  
  // reward reaching and maintaining a desired absolute body height in the air
- `flight_horizontal_drift_penalty`  
  // discourage unwanted horizontal motion during flight
- `flight_roll_stability`  
  // keep body roll small while airborne
- `flight_pitch_stability`  
  // keep body pitch small while airborne
- `flight_left_right_symmetry`  
  // keep airborne posture left-right symmetric
- `flight_action_rate_penalty`  
  // reduce excessive action changes during flight

### Phase 3 — Landing
- `landing_max_height_task_reward`  
  // give a task-level reward based on how close the achieved max height is to the target
- `landing_vertical_acceleration_penalty`  
  // reduce vertical impact acceleration at landing
- `landing_vertical_velocity_penalty`  
  // reduce vertical landing speed
- `landing_roll_stability`  
  // keep body roll small during landing and recovery
- `landing_pitch_stability`  
  // keep body pitch small during landing and recovery
- `landing_angular_velocity_penalty`  
  // reduce body angular velocity after touchdown
- `landing_stable_contact_reward`  
  // encourage stable foot-ground contact after landing
- `landing_joint_limit_penalty`  
  // discourage landing with joints near their limits

---

## Notes
- Phases are monotonic and only move forward.
- All transition conditions are heuristic and should use short-duration persistence rather than one-step triggers.
- Thresholds, target heights, and reward coefficients are all tuning parameters.
- Reward formulas are intentionally omitted here; this file only defines the phase structure and reward-term intent.

