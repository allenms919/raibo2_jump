# Jump Task Modification Prompt

Please modify the jump-task codebase according to the finalized decisions below. Do **not** include abandoned alternatives or earlier brainstorming. Implement only what is specified here.

---

## 1. Add jump phase to the actor observation as one-hot

### Goal
Expose the current jump phase to the policy through the actor observation.

### Required changes

#### `trainManager.hpp`
- Add a public getter:
  - `int getJumpPhase() const { return jumpPhase_; }`

#### `raibotController.hpp`
- Increase `obDim_` from **45** to **49**.
- Add a controller-local member variable:
  - `int jumpPhase_ = 0;`
- Add a setter:
  - `void setJumpPhase(int phase) { jumpPhase_ = phase; }`
- Extend `updateObservation()` so that the 4-dim one-hot jump phase is appended to `obDouble_`:
  - phase 0 -> `[1,0,0,0]`
  - phase 1 -> `[0,1,0,0]`
  - phase 2 -> `[0,0,1,0]`
  - phase 3 -> `[0,0,0,1]`

#### `Environment.hpp`
- In `updateInputs()`, before `controller_.updateObservation(...)`, pass the phase from the manager to the controller:
  - `controller_.setJumpPhase(manager_.getJumpPhase());`

### Important note
- Because the actor observation dimension changes from 45 to 49, the existing observation normalizer / old checkpoints become incompatible.
- Assume **fresh training**.

---

## 2. Add explicit success termination with positive terminal reward

### Problem
Currently, if the robot does not fall, the episode can remain in landing until `max_time`. This makes the policy exploit the task by minimizing prep/push/flight and quickly entering landing, sometimes only making a tiny hop instead of a real jump.

### Required behavior
Add an explicit **success terminal condition**.

- When the robot is in **phase 3 (landing)** and has **all four feet in contact** for a short stable duration (heuristic), terminate the episode early as **success**.
- This success termination must give a **positive terminal reward**.
- This success reward is **separate from** the existing fall terminal penalty (currently `-10`).

### Additional change
- Remove / comment out `landing_stable_contact_reward`.
- The new success terminal reward should replace its role.

### Logging / diagnostics
Please distinguish episode ending reasons as:
- `success`
- `fall/failure`
- `timeout`

Record the following as **diagnostic-only metrics**:
- `done_success`
- `done_fall`
- `done_timeout`

These metrics are for wandb/logging only and **must not contribute to the total reward sum or PPO training signal**.

Use one-hot style logging:
- success episode -> `(1,0,0)`
- fall episode -> `(0,1,0)`
- timeout episode -> `(0,0,1)`

---

## 3. Replace the old absolute-height Gaussian reward

### Problem
The previous reward:

```cpp
rewards_->record("flight_absolute_height_reward",
                 std::exp(-5.0 * std::pow(height - desiredHeight, 2)));
```

acts like **target-height tracking**, not true jump encouragement. It saturated too early and encouraged an overly easy height target.

### Replace it with two transition-based rewards
Use a hard-coded nominal standing reference height:
- `reference_height = 0.54` meters

#### (A) Crouch reward — small / weak
- During **phase 0**, track the **minimum body height**.
- At the **phase 0 -> phase 1 transition**, give a **small one-time crouch reward** based on:
  - `reference_height - min_body_height_phase0`
- This reward should be **weaker** than the jump/peak reward.

#### Crouch clipping rule
- If body height goes below **0.2 m**, do **not** provide additional crouch benefit below that.
- In other words, crouch depth should be clipped so that values below `0.2` are treated as `0.2`.

#### (B) Jump / peak reward — stronger
- During **phases 1 and 2**, track the **maximum body height**.
- At **phase 3 entry**, give a **stronger one-time jump reward** based on:
  - `peak_body_height_phase1_2 - reference_height`

### Notes
- The jump/peak reward should be the main height-related encouragement.
- The crouch reward is only a weak auxiliary signal.
- Remove / comment out the old `flight_absolute_height_reward`.

---

## 4. Time penalties

### Keep
- Keep the **phase 0 time penalty**.
- Reason: the policy must not stand still forever without initiating the jump.

### Remove
- Remove / comment out the **phase 1 (push) time penalty** for now.
- In practice the jump already finishes well within about **2.5 s**, so phase 1 time pressure is not needed at this stage.
- We may reintroduce it later only if push becomes abnormally long.

---

## 5. Comment out unused reward terms instead of recording zero-valued ones

### Problem
Some reward terms are currently set to coefficient 0 but still recorded, which clutters wandb and makes it harder to interpret active rewards.

### Required change
- For reward terms that are currently unused, **comment them out** instead of continuing to record zeros.
- The goal is for wandb/logging to show only the reward terms that are actually active and meaningful in the current jump setup.

---

## 6. General implementation expectations

- Keep the implementation minimal and consistent with the existing code style.
- Do not introduce unnecessary architectural changes.
- Prefer commenting out deprecated reward terms rather than deleting them entirely, if that helps preserve readability.
- The new diagnostic done-reason metrics must remain separated from the actual reward sum.

---

## Summary of finalized decisions

1. Add jump phase one-hot to actor observation (`45 -> 49`).
2. Add explicit **success terminal** with positive reward.
3. Remove `landing_stable_contact_reward`.
4. Log `done_success`, `done_fall`, `done_timeout` as **diagnostic-only**, not reward.
5. Replace old Gaussian absolute-height reward with:
   - small crouch reward at `phase0 -> phase1`
   - stronger peak-height reward at `phase3` entry
   - both referenced to hard-coded nominal height `0.54`
   - crouch clipped below `0.2 m`
6. Keep phase 0 time penalty.
7. Remove phase 1 time penalty.
8. Comment out unused reward recordings instead of logging zeros.

