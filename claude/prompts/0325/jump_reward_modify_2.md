# Jump Reward Modification Request (Round 2)

Please update the jump reward / terminal reward logic based on the following requirements.

## Goal

The goal is to preserve early jump exploration while avoiding a design where the policy learns that “not jumping” is safest.
In particular:

- Phase 0 should still strongly encourage the robot to stand stably.
- After Phase 1 begins, terminal penalty should still exist, but it should be weaker early in training and become stronger later.
- We want to avoid landing reward terms that punish unavoidable landing dynamics too directly.
- We want to keep the existing repository style and curriculum mechanism as much as possible.

---

## 1. Terminal reward: phase-dependent handling

### Requirement
Do **not** use the same terminal penalty equally for all jump phases.

### Desired behavior
- **Phase 0**: terminal penalty should remain strong from the beginning.
- **Phase 1 and later**: terminal penalty should use curriculum scaling so that it is weaker early in training and stronger later.

### Important change
For **Phase 1+**, use a curriculum that behaves like:

- **`-1 >> -10`**
- not `0 >> -10`

Reason:
- `0 >> -10` makes failure after Phase 1 effectively free at the beginning.
- `-1 >> -10` preserves a small explicit failure cost early, while still avoiding an overly strong anti-jump pressure.

### Implementation preference
Because of the code structure, the simplest modification is:

- keep Phase 0 terminal reward strong/fixed
- apply curriculum scaling only for Phase 1+

Please implement it in the simplest clean way consistent with the current codebase style.

---

## 2. prep_time_penalty / push_time_penalty

### Requirement
Keep the current **excess-based threshold formulation**.

We previously considered exponential time penalties, but decided **not** to use them because they may destabilize reward scale too much.

### Desired form
Use this style:

```cpp
constexpr double kPrepThreshold = ...;
double excess = std::max(0.0, phaseTimer_ - kPrepThreshold);
rewards_->record("prep_time_penalty", excess);
```

And similarly for push phase.

### Reason
- No penalty before the threshold
- Linear penalty after the threshold
- Easier to interpret and tune
- Less likely to dominate other rewards than exponential forms

Please keep this design.

---

## 3. Landing penalties: simplify and remove physically awkward terms

We re-evaluated the landing penalties and decided that some of them are conceptually problematic for early jump learning.

### Remove / comment out these landing terms
Please comment out the reward terms and coefficients (do not fully delete the shape of the code if possible):

- `landing_vertical_acceleration_penalty`
- `landing_angular_velocity_penalty`

### Reason
#### landing_vertical_acceleration_penalty
During landing, deceleration itself produces large acceleration.
If acceleration is penalized directly, even a good braking / deceleration strategy may be punished.
This makes the term poorly aligned with the real objective.

#### landing_angular_velocity_penalty
During landing, the robot may need corrective rotational motion to recover posture.
Penalizing angular velocity directly may discourage necessary stabilization behavior.

### Keep posture stabilization instead
Use the existing landing posture stabilization terms instead:

- `landing_roll_stability`
- `landing_pitch_stability`

These are more outcome-oriented and better aligned with the goal.

---

## 4. Replace landing vertical velocity penalty with velocity reduction reward

### Change requested
Do **not** keep the current logic of simply penalizing vertical velocity during landing.

Instead, redesign this term into a reward that reflects **reduction of vertical speed during landing**.

### Intent
We do **not** want to punish the mere fact that the robot is descending when landing begins.
We want to reward successful braking / damping during landing.

### Desired semantics
A reward should increase when:
- vertical downward speed at the beginning of landing is reduced during the landing process
- the robot successfully dissipates downward motion

### High-level guidance
Please implement a term conceptually like:

- measure vertical velocity at landing start
- compare it with later vertical velocity during landing / stabilization
- reward reduction in downward speed

You can choose the most natural implementation consistent with the existing code structure, but the semantic goal is:

**reward vertical velocity reduction, not raw downward velocity punishment**

If there are multiple clean options, choose the simplest one.

---

## 5. Curriculum classification summary

Please use the following policy for curriculum / non-curriculum grouping.

### Should NOT use curriculum
Keep these as non-curriculum:

- `push_vertical_velocity_reward`
- `flight_absolute_height_reward`
- `landing_max_height_task_reward`
- `landing_stable_contact_reward`
- `prep_time_penalty`
- `push_time_penalty` (if present in the same threshold-excess style)
- Phase 0 strong terminal penalty

### Should use curriculum
Use curriculum for the other retained shaping / regularization terms, including the new **Phase 1+ terminal penalty**, in the same style as the existing repo.

For the Phase 1+ terminal penalty, use the equivalent of:

- **`-1 >> -10`**

and integrate it into the current curriculum mechanism cleanly.

---

## 6. Preserve repo style

### Important
Please preserve the current repository style as much as possible:

- follow the existing reward registration / coefficient style
- follow the existing curriculum handling pattern
- add curriculum handling through the current update/curriculum flow rather than introducing a totally separate system
- if a term is removed conceptually, prefer **commenting out** rather than aggressively deleting structure, when reasonable

---

## 7. Deliverables requested from you

Please modify the relevant code and config accordingly, and then summarize:

1. exactly which reward terms were changed
2. how the Phase 1+ terminal curriculum was implemented
3. how the new landing vertical velocity reduction reward was defined
4. which coefficients were commented out
5. any assumptions or small implementation choices you made
