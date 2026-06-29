# Claude Prompt — Jump Phase / Reward Logic Revision

Please modify the current jump-mode implementation according to the following requirements.

## Overall principles
- Keep the **monotonic phase progression** exactly as a forward-only system.
- Keep the overall phase order as:
  - `ph0 = prep`
  - `ph1 = push`
  - `ph2 = flight`
  - `ph3 = land`
- Rename **phase3** from **landing** to **land** everywhere relevant in code/comments/reward names/logging.
- Keep the **phase presence indicators** as:
  - `ph0_active`
  - `ph1_active`
  - `ph2_active`
  - `ph3_active`

## updateJumpPhase logic
Please revise `updateJumpPhase()` so that the phase transitions follow the rules below.

### ph0 prep -> ph1 push
Transition from prep to push when **both** conditions are satisfied:
1. the prep phase has lasted for at least **1.0 s**
2. all **4 foot contacts** have been maintained for at least **0.5 s**

### ph1 push -> ph2 flight
Transition from push to flight when:
- **1 or fewer** foot contacts are maintained for at least **0.02 s**

### ph2 flight -> ph3 land
Transition from flight to land when:
- **1 or more** foot contacts are maintained for at least **0.02 s**

### ph3 land success termination
In the land phase, mark **success terminate** when:
- all **4 feet** remain in contact for at least **1.0 s**

Keep the existing **done_success** and **done_fall** logic framework, but update the success timing/conditions above to match this new design.

## Reward design
Please update the reward terms as follows.

### Remove / replace old stability terms
- Remove the old separate roll/pitch stability rewards.
- Replace them with orientation-based rewards where specified below.

### ph0_prep_orientation
Add:
- `ph0_prep_orientation`

Meaning:
- reward how close the **base frame z-axis** is to the **world frame z-axis**
- use an **exponential-form reward**
- orientation reward should become largest when the two z-axes are aligned

Example: 
double base_z_world = rot_.e()(2, 2);
rewards_->record("ph0_prep_orientation", std::exp(-0.4 * std::pow(1.0 - base_z_world, 2)));
- you do not have to follow the example exactly, this is meant to help your understanding.

### ph1_push_vertical_vel
Add / revise:
- `ph1_push_vertical_vel`

Meaning:
- compute the **world-frame z-axis component** of the body/base velocity
- multiply it by an orientation-related exponential term so that upward motion is rewarded most when the robot is better aligned with the world z-axis

Intended structure:
- body velocity projected onto **world z-axis**
- multiplied by
  - `k * exp(orientation alignment term)` in the intended sense we discussed
- the key intention is:
  - strong reward for upward velocity in the **world vertical direction**
  - reduced reward if the robot is significantly tilted
- do **not** add a separate `ph1` orientation reward

Example:
rewards_->record("ph1_push_vertical_vel", gv_.e()(2) * std::exp(-0.4 * std::pow(1.0 - rot_.e().col(2).dot(Eigen::Vector3d::UnitZ()), 2)));
- you do not have to follow the example exactly, this is meant to help your understanding.

### ph2_flight_increment
Add:
- `ph2_flight_increment`

Meaning:
- during flight, keep tracking the **maximum height reached so far**
- if the current height is higher than the previous maximum height, give reward proportional to the **increment only**
- if the current height does not exceed the previous max, give no increment reward

Intention:
- reward only **new max-height improvement**
- do **not** reward simply staying high for a long time
- avoid incentivizing delayed touchdown / hard falling behavior just to accumulate height reward during descent

Example:
double current_height = gc_[2];
rewards_->record("ph2_flight_increment", std::max(0.0, current_height -maxBodyHeightAchieved_));
maxBodyHeightAchieved_ = std::max(maxBodyHeightAchieved_, current_height);
- you do not have to follow the example exactly, this is meant to help your understanding.
- initialize maxBodyHeightAchieved as current body height when entering phase 2


### ph2_flight_orientation
Add:
- `ph2_flight_orientation`

Meaning:
- reward how close the **base frame z-axis** is to the **world frame z-axis**
- use an exponential-form reward

### ph3_land_orientation
Add:
- `ph3_land_orientation`

Meaning:
- reward how close the **base frame z-axis** is to the **world frame z-axis**
- use an exponential-form reward

## Termination / done signals
- Keep:
  - `done_success`
  - `done_fall`
- Remove:
  - `done_timeout`
- Reason:
  - timeout is not meaningfully visible in our current WandB usage, so it is not needed as a logged done category

## Implementation notes
- Preserve the current jump-mode structure as much as possible rather than rewriting unrelated parts.
- Prefer minimal, local modifications in the existing codebase.
- Update reward naming, logging, and any reward recording calls consistently.
- Make sure renamed phase terminology (`land`) is reflected consistently in comments / labels / reward names / transition logic where relevant.
- Keep the logic easy to read and debug.

## Expected deliverable
Please:
1. modify the relevant code
2. summarize exactly what changed
3. point out any hyperparameters that likely need tuning after the change

## Additional safety / basic reward policy
Because the current goal is to discover an initial jump motion rather than optimize energy efficiency or smooth locomotion quality, please revise the basic rewards as follows.

### Torque limit penalty
Keep a safety-style torque penalty only:
- apply penalty **only when** the absolute joint torque exceeds **60**
- the penalty should be proportional to the **squared excess**
- i.e. for each joint, use the form:
  - `max(0, abs(torque) - 60)^2`

### Joint velocity limit penalty
Keep a safety-style joint velocity penalty only:
- apply penalty **only when** the absolute joint velocity exceeds **20 rad/s**
- the penalty should be proportional to the **squared excess**
- i.e. for each joint, use the form:
  - `max(0, abs(joint_velocity) - 20)^2`

### Smoothness / acceleration terms
For now, keep the following basic rewards disabled / set effectively to zero:
- `basic_smoothness`
- `basic_smoothness2`
- `basic_joint_accel`

### Intention
The purpose of this change is:
- do **not** suppress the initial discovery of an explosive jump motion with generic energy-efficiency or smoothness regularization
- keep only minimal safety penalties near hardware-related limits