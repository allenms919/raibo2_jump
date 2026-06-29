# jump_phase_monotonic_fix.md

Please modify the jump phase transition logic so that **jump phases are strictly monotonic and never go backward**.

## Problem

In the current `updateJumpPhase()` logic, phase transitions are not robust enough conceptually, and I want the phase logic to be treated as a **monotonic state machine**.

The jump phase must only move forward:

- `0 -> 1`
- `1 -> 2`
- `2 -> 3`

and then stay at `3` until episode end.

It must **never** do any backward transition such as:

- `1 -> 0`
- `2 -> 1`
- `2 -> 0`
- `3 -> 2`

Even if the robot temporarily loses the condition that triggered the current phase, the phase should not regress.

## Current code context

```cpp
void updateJumpPhase() {
  phaseTimer_ += control_dt_;

  double roll, pitch;
  getRollPitch(roll, pitch);

  if (jumpPhase_ == 0) {
    bool stable = allFeetInContact()
               && std::abs(roll)  < 0.1
               && std::abs(pitch) < 0.1
               && getLeftRightAsymmetry() < 0.05;
    prepReadyDuration_ = stable ? prepReadyDuration_ + control_dt_ : 0.0;
    if (prepReadyDuration_ > 0.1) {
      jumpPhase_ = 1;
      phaseTimer_ = prepReadyDuration_ = 0.0;
    }
  }
  else if (jumpPhase_ == 1) {
    flightPersistDuration_ = allFeetAirborne()
                           ? flightPersistDuration_ + control_dt_ : 0.0;
    if (flightPersistDuration_ > 0.02) {
      jumpPhase_ = 2;
      maxBodyHeightAchieved_ = gc_(2);
      phaseTimer_ = flightPersistDuration_ = 0.0;
    }
    if (phaseTimer_ > 2.0) {
      jumpPhase_ = 3;
      landingStartVelZ_ = bodyLinearVel_[2];
      phaseTimer_ = flightPersistDuration_ = 0.0;
    }
  }
  else if (jumpPhase_ == 2) {
    maxBodyHeightAchieved_ = std::max(maxBodyHeightAchieved_, gc_(2));
    flightPersistDuration_ = anyFootInContact()
                           ? flightPersistDuration_ + control_dt_ : 0.0;
    if (flightPersistDuration_ > 0.02) {
      jumpPhase_ = 3;
      landingStartVelZ_ = bodyLinearVel_[2];
      phaseTimer_ = flightPersistDuration_ = 0.0;
    }
  }
  // Phase 3: stays until episode end
}
```

## What I want

Please refactor this into an explicitly monotonic phase transition logic.

### Requirements

1. `jumpPhase_` must only increase or stay the same.
2. Once a phase is entered, it should never revert to a previous phase.
3. Phase 3 should be absorbing: once entered, remain there until episode end.
4. Keep the existing phase meanings:
   - Phase 0 = preparation / stable standing
   - Phase 1 = push / takeoff attempt
   - Phase 2 = flight
   - Phase 3 = landing / post-contact
5. Preserve the current repository coding style as much as possible.

## Preferred implementation style

Please keep the overall structure simple and close to the current codebase style.

Good options include:
- keeping the `if / else if` structure but making the monotonic behavior explicit
- or using a small helper for forward-only transition if that keeps the code cleaner

But please do **not** redesign the whole system into a completely different architecture.

## Important semantic requirement

The issue is **not** that I want to “re-detect” the best phase every timestep.
I want a **forward-only finite state machine**.

In other words:

- Phase conditions should be used only to decide whether to move to the **next** phase.
- Failure of a condition should never cause regression to an earlier phase.
- Temporary contact glitches / posture changes after entering a phase must not send the state backward.

## Deliverables

Please make the code change and then summarize:

1. how you enforced monotonic forward-only transitions
2. whether any phase timers / persistence durations were reset behaviorally changed
3. any corner-case assumptions you made
